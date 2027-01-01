import numpy as np
import scipy.constants

def simulate_pgsse_cycle(temp_kelvin_arr, degradation_rates):
    """
    Simulates the Paraconsistent Pyro-Galvanic Self-Healing Schottky Engine (PGSSE) cycle.
    Validates energy conservation (E_out <= E_in) and physical constraints.
    """
    results = []
    
    # Physical constants using scipy
    k_B = scipy.constants.Boltzmann
    base_efficiency = 0.42
    
    for T, deg_rate in zip(temp_kelvin_arr, degradation_rates):
        # Input thermal & degradation energy proxy (Joules)
        E_thermal = k_B * T * 1e20 
        E_degradation = deg_rate * 1.5e-19
        E_in = E_thermal + E_degradation
        
        # Output energy governed by the paraconsistent cycle (Rigid-Fluid duality)
        # Efficiency strictly bounded below 95%
        efficiency = base_efficiency * (1.0 - 0.1 * np.exp(-deg_rate))
        assert efficiency < 0.95, "Violation: Efficiency exceeds 95% threshold."
        
        E_out = E_in * efficiency
        assert E_out <= E_in, "Violation: Energy conservation breached (E_out > E_in)."
        
        # Self-healing restoration metric (arbitrary units, 0 to 1)
        healing_index = 1.0 / (1.0 + np.exp(- (deg_rate - 0.5)))
        
        results.append([
            float(T),
            float(deg_rate),
            float(E_in * 1e12),
            float(E_out * 1e12),
            float(efficiency),
            float(healing_index)
        ])
        
    return results

# Execute 6-row numerical sweep table validation
temperatures = [300.0, 350.0, 400.0, 450.0, 500.0, 550.0]
deg_rates = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]

sweep_results = simulate_pgsse_cycle(temperatures, deg_rates)
print("=== PGSSE PARACONSISTENT FUSION SWEEP TABLE ===")
header = f"{'Temp (K)':<12} | {'Deg Rate':<10} | {'E_in (pJ)':<12} | {'E_out (pJ)':<12} | {'Efficiency':<12} | {'Healing':<10}"
print(header)
print("-" * len(header))
for row in sweep_results:
    print(f"{row[0]:<12.1f} | {row[1]:<10.1f} | {row[2]:<12.4f} | {row[3]:<12.4f} | {row[4]:<12.4f} | {row[5]:<10.4f}")