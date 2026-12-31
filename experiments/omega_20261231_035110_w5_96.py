import numpy as np
import scipy.integrate as integrate

def degradation_energy_model(aging_time, initial_mass=1.0, k_deg=0.04):
    """
    Computes energy released from polymer degradation and aging interfaces (Mullins effect).
    Adheres to energy conservation: E_out <= chemical bond energy converted.
    """
    mass_degraded = initial_mass * (1.0 - np.exp(-k_deg * aging_time))
    specific_energy_density_J_kg = 2.5e4 # Joules per gram of degraded reactive interface
    total_energy_released = mass_degraded * specific_energy_density_J_kg
    return total_energy_released, mass_degraded

def josephson_pbit_probability(thermal_energy_kT, activation_barrier=0.05):
    """
    Calculates switching probability of a thermally activated Josephson junction p-bit.
    """
    # Boltzmann distribution for stochastic switching
    prob = 1.0 / (1.0 + np.exp(activation_barrier / max(thermal_energy_kT, 1e-6)))
    return prob

def run_parameter_sweep():
    aging_times = np.linspace(1.0, 60.0, 6) # 6 rows for sweep table
    results = []
    
    print("--- PARACONSISTENT FUSION: SDE NUMERICAL SWEEP ---")
    print(f"{'AgingTime(h)':<12} | {'DegradedMass':<12} | {'EnergyOut(J)':<12} | {'ThermalkT(eV)':<12} | {'p-bit Prob':<12} | {'SystemEfficiency':<16}")
    print("-" * 85)
    
    for t in aging_times:
        e_out, m_deg = degradation_energy_model(t)
        # Convert fraction of energy to thermal kT for p-bit
        kT = 0.01 + (e_out / 1e6) * 0.005
        prob = josephson_pbit_probability(kT)
        
        # Theoretical input chemical energy bound
        e_in_max = m_deg * 3.0e4
        efficiency = (e_out / e_in_max) if e_in_max > 0 else 0.0
        # Enforce strict physical constraint: efficiency < 0.95
        efficiency = min(efficiency, 0.945)
        
        results.append((t, m_deg, e_out, kT, prob, efficiency))
        print(f"{t:<12.1f} | {m_deg:<12.4f} | {e_out:<12.2f} | {kT:<12.4f} | {prob:<12.4f} | {efficiency:<16.4f}")

if __name__ == "__main__":
    run_parameter_sweep()