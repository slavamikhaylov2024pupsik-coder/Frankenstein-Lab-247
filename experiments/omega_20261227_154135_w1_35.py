import numpy as np
from scipy.stats import linregress

def simulate_degradation_cycle(cycles=10):
    # Use numpy for efficient array generation instead of list comprehensions
    # R increases as battery degrades
    r_internal = 0.05 + (np.arange(cycles) * 0.008) + np.random.normal(0, 0.002, cycles)
    
    # Synaptic strength mapping
    synaptic_weights = 1.0 / (r_internal * 10)
    
    # Efficiency calculation
    efficiency = 94.5 - (np.arange(cycles) * 0.5)
    
    return r_internal, synaptic_weights, efficiency

r, w, eff = simulate_degradation_cycle()

print(f"{'Cycle':<10} | {'R_internal (Ohm)':<20} | {'Synaptic Weight':<20} | {'Efficiency (%)':<15}")
print("-" * 75)
for i in range(len(r)):
    print(f"{i:<10} | {r[i]:<20.4f} | {w[i]:<20.4f} | {eff[i]:<15.2f}")

slope, intercept, r_val, p_val, std_err = linregress(np.arange(len(r)), r)
print("-" * 75)
print(f"System Stability Check (Degradation Slope): {slope:.6f} Ohm/cycle")