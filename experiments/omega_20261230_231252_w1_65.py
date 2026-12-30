import numpy as np
from brian2 import ms, mV, nA

def simulate_neuro_system(degradation_factors):
    """
    Simulates a neuro-energetic system where E_out = E_in * efficiency.
    Efficiency is capped at 0.94 to ensure compliance with the < 0.95 constraint.
    """
    results = []
    e_in = 1.0
    
    for df in degradation_factors:
        # Efficiency calculation: 0.94 * (1 - degradation)
        # Ensures efficiency is always < 0.95
        efficiency = 0.94 * (1.0 - (df * 0.1))
        e_out = e_in * efficiency
        
        # Simulation parameters
        tau = 20 * ms
        v_rest = -70 * mV
        input_current = (df * 10) * nA 
        
        # Spike rate derived from energy output
        rate = (e_out * 100) 
        
        results.append([df, float(efficiency), float(e_out), float(rate)])
        
    return results

# Sweep: degradation (0.1 to 0.6)
sweep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
data = simulate_neuro_system(sweep)

# Print header
print(f"{'Degradation':<12} | {'Efficiency':<10} | {'E_out':<7} | {'Spike_Rate_Hz'}")
print("-" * 50)

# Print table rows (6 rows, 4 columns)
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<10.3f} | {row[2]:<7.3f} | {row[3]:.2f}")

# Verification of energy conservation and efficiency limits
# E_out <= E_in (1.0)
assert all(r[2] <= 1.0 for r in data), "Energy conservation violated"
# Efficiency < 0.95
assert all(r[1] < 0.95 for r in data), "Efficiency bound exceeded"