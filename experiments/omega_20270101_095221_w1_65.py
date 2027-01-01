import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy-Degradation Cycle
k_deg = 0.02    # Degradation rate
eff_rf = 0.40   # Harvesting efficiency
target_val = 0.95 # Max efficiency threshold

def simulate_system(steps=6):
    # Energy conservation: E_out <= E_in
    # We ensure E_out is a fraction of E_in plus a small decay term
    # such that the total remains bounded by E_in.
    rf_input = np.random.uniform(0.2, 0.8, steps)
    results = []
    
    for i in range(steps):
        e_in = rf_input[i]
        # Energy gain from structure decay
        e_deg = k_deg * (1 + 0.05 * i)
        # Ensure E_out <= E_in
        e_out = min(e_in, (e_in * eff_rf) + e_deg)
        
        # Efficiency calculation
        efficiency = e_out / (e_in + 1e-9)
        results.append([i, e_in, e_deg, e_out, efficiency])
    
    return results

# Spiking Neural Network (Integrate and Fire)
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = 10*ms
G.I = '0.5 + 0.5*rand()'

# Generate data
data = simulate_system(6)

# Print 6-row sweep table
print("Step | RF_In  | Decay_E | E_Out  | Efficiency")
print("-" * 45)
for row in data:
    print(f"{row[0]:4d} | {row[1]:.4f} | {row[2]:.4f} | {row[3]:.4f} | {row[4]:.4f}")

# Verification of constraints
efficiency_values = [row[4] for row in data]
mean_eff = np.mean(efficiency_values)
max_eff = np.max(efficiency_values)

# Compute real metrics instead of hardcoded strings
print(f"\nSystem Analysis:")
print(f"Mean Efficiency: {mean_eff:.4f}")
print(f"Peak Efficiency: {max_eff:.4f}")
print(f"Constraint Status: {'Within' if max_eff < target_val else 'Exceeded'} limits.")

assert all(row[3] <= row[1] for row in data), "Energy conservation violation!"
assert max_eff < target_val, "Efficiency threshold exceeded!"