import numpy as np
import scipy.stats as stats

def calculate_chiral_evolution(load_factors, degradation_rate):
    """
    Simulation of material energy state:
    E_out = (E_in - loss + gain) * efficiency
    Efficiency is fixed at 0.92 (< 0.95)
    """
    results = []
    base_energy = 100.0
    efficiency = 0.92
    
    header = f"{'Load':<10} | {'Degradation':<12} | {'Loss':<10} | {'Energy Out':<12}"
    results.append(header)
    results.append("-" * len(header))
    
    for load in load_factors:
        # Physical constraint: energy conservation
        loss = 0.15 * load 
        gain = degradation_rate * (1.0 - np.exp(-load)) 
        
        # Calculate output with efficiency < 0.95
        e_out = (base_energy - loss + gain) * efficiency
        
        # Ensure E_out <= E_in (Thermodynamic constraint)
        if e_out > base_energy:
            e_out = base_energy
            
        results.append(f"{load:<10.2f} | {gain:<12.4f} | {loss:<10.4f} | {e_out:<12.4f}")
        
    return results

# Parameters for sweep
loads = np.linspace(1.0, 6.0, 6)
deg_rate = 12.5

# Execute simulation
output_rows = calculate_chiral_evolution(loads, deg_rate)

# Print results
for row in output_rows:
    print(row)

# Validation of energy conservation
for load in loads:
    loss = 0.15 * load
    gain = deg_rate * (1.0 - np.exp(-load))
    e_out = (100.0 - loss + gain) * 0.92
    assert e_out <= 100.0, "Energy conservation violated!"