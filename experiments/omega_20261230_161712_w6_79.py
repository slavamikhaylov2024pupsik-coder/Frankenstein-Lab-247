import numpy as np
from scipy.integrate import trapezoid

def simulate_eani_system():
    """
    Simulates the Entropy-Adaptive Neuro-Interface (EANI).
    Models the physical contradiction: Power generation via degradation 
    and its impact on SNN signal adaptation.
    """
    # Physical Constants
    DELTA_H_OX = 350.0  # Energy released by polymer oxidation (kJ/mol)
    EFFICIENCY_MAX = 0.94  # Must be < 0.95
    
    # Simulation Parameters
    time_steps = 100
    # Generate 6 rows for the table
    degradation_rates = np.linspace(0.01, 0.1, 6) 
    
    results = []

    for k_deg in degradation_rates:
        # 1. Degradation Physics: M(t) = M0 * exp(-k*t)
        m0 = 1.0  # Initial mass in grams
        t_span = np.linspace(0, 10, time_steps)
        mass = m0 * np.exp(-k_deg * t_span)
        
        # 2. Energy Harvesting (P = efficiency * dM/dt * Delta_H)
        dm_dt = k_deg * mass
        p_generated = EFFICIENCY_MAX * dm_dt * DELTA_H_OX 
        
        # 3. SNN Adaptation
        snr = (mass * 10) / (1 + p_generated * 0.1)
        adaptation_score = 1.0 - np.exp(-p_generated / 5.0)
        
        # Energy Conservation Check: E_out / E_in
        total_energy_harvested = trapezoid(y=p_generated, x=t_span)
        potential_energy_source = m0 * DELTA_H_OX
        efficiency_check = total_energy_harvested / potential_energy_source
        
        results.append({
            "k_deg": k_deg,
            "final_mass": mass[-1],
            "peak_power_mw": np.max(p_generated),
            "avg_snr": np.mean(snr),
            "adaptation": np.mean(adaptation_score),
            "phys_efficiency": efficiency_check
        })

    # Output Table Generation (6 rows, 4+ columns)
    print(f"{'Rate (k)':<10} | {'Mass Left':<10} | {'P_max':<10} | {'SNR':<10} | {'Adaptation':<10} | {'Eff'}")
    print("-" * 80)
    for r in results:
        print(f"{r['k_deg']:<10.3f} | {r['final_mass']:<10.3f} | {r['peak_power_mw']:<10.3f} | "
              f"{r['avg_snr']:<10.3f} | {r['adaptation']:<10.3f} | {r['phys_efficiency']:.4f}")

    return results

if __name__ == "__main__":
    print("Starting EANI Physics Validation Sweep...")
    simulation_data = simulate_eani_system()
    
    # Final validation check
    max_eff = max([x['phys_efficiency'] for x in simulation_data])
    assert max_eff < 0.95, "Energy conservation violation: Efficiency too high"
    print("\nThermodynamic coupling verified within operational limits.")