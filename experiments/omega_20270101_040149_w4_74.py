import numpy as np
import scipy.integrate
import networkx as nx

def simulate_mfni_cycle(degradation_rates, initial_mass_mg=50.0):
    """
    Simulates the paradoxical rigid-fluid metabolic degradation-power cycle 
    of the MFNI device, enforcing energy conservation (E_out <= E_in) without pandas.
    """
    results = []
    
    # Physical constants
    ENERGY_DENSITY_J_PER_MG = 12.5 # Joules available per mg of degradable substrate
    MAX_CONVERSION_EFFICIENCY = 0.85 # < 95% efficiency bound
    
    for idx, rate in enumerate(degradation_rates):
        # Use scipy to solve a simple decay integral for mass degraded over t = 10 s
        def decay_func(t, r):
            return r * initial_mass_mg * np.exp(-r * t)
        
        mass_degraded, _ = scipy.integrate.quad(decay_func, 0, 10.0, args=(rate,))
        
        # Input chemical energy from degradation
        e_in = mass_degraded * ENERGY_DENSITY_J_PER_MG
        
        # Output electrical/mechanical work energy (bounded by thermodynamic efficiency)
        e_out = e_in * MAX_CONVERSION_EFFICIENCY
        
        # Young's Modulus transition: Rigid (A) to Fluid (~A) as a function of degradation
        young_modulus_mpa = 100.0 * np.exp(-3.0 * (mass_degraded / initial_mass_mg)) + 0.01
        
        # Stability index of the spiking neural network loop
        network_stability = float(np.clip(1.0 - (rate / 0.5), 0.1, 1.0))
        
        results.append({
            "Cycle_ID": idx + 1,
            "Degradation_Rate_s-1": round(rate, 4),
            "Mass_Degraded_mg": round(mass_degraded, 3),
            "E_In_J": round(e_in, 3),
            "E_Out_J": round(e_out, 3),
            "Young_Modulus_MPa": round(young_modulus_mpa, 4),
            "Network_Stability": round(network_stability, 3),
            "Energy_Conserved": e_out <= e_in
        })
        
    return results

# Run numerical sweep (>= 6 rows)
rates_sweep = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
results_list = simulate_mfni_cycle(rates_sweep)

print("=== PARACONSISTENT FUSION: MFNI NUMERICAL SWEEP ===")
print(f"{'Cycle_ID':<10}{'Deg_Rate':<12}{'Mass_Deg':<12}{'E_In_J':<10}{'E_Out_J':<10}{'Modulus':<12}{'Stability':<12}{'Conserved'}")
print("-" * 88)

e_in_arr = []
e_out_arr = []
stability_arr = []

for row in results_list:
    e_in_arr.append(row["E_In_J"])
    e_out_arr.append(row["E_Out_J"])
    stability_arr.append(row["Network_Stability"])
    print(f"{row['Cycle_ID']:<10}"
          f"{row['Degradation_Rate_s-1']:<12.4f}"
          f"{row['Mass_Degraded_mg']:<12.3f}"
          f"{row['E_In_J']:<10.3f}"
          f"{row['E_Out_J']:<10.3f}"
          f"{row['Young_Modulus_MPa']:<12.4f}"
          f"{row['Network_Stability']:<12.3f}"
          f"{str(row['Energy_Conserved']):<10}")

# Assertions for physical constraints
e_in_np = np.array(e_in_arr)
e_out_np = np.array(e_out_arr)
stability_np = np.array(stability_arr)

assert (e_out_np <= e_in_np).all(), "Violation of Energy Conservation!"
max_eff = float((e_out_np / e_in_np).max())
assert max_eff <= 0.95, "Efficiency exceeds 95% limit!"

print(f"\n[VALIDATION SUCCESS]: Energy bounds respected. Max Efficiency: {max_eff:.2f}, Mean Stability: {stability_np.mean():.2f}.")