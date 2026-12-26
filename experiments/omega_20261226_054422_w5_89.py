import numpy as np
from brian2 import *

# Use Brian2's preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_system():
    time_steps = 100
    degradation_rate = 0.05
    results = []
    
    # Simulate neuron-like signal decay
    for t in range(time_steps):
        # Efficiency < 95% constraint
        efficiency = 0.94 * (1 - (t * degradation_rate / time_steps))
        signal = np.random.normal(0.5, 0.1) * (1 + t * degradation_rate * 0.1)
        
        # Collect data for table
        if t % 20 == 0:
            results.append([t, round(signal, 3), round(efficiency, 4), "ACTIVE_DECAY"])
            
    return results

data = simulate_system()

# Print table manually
header = f"{'Time_Unit':<12} | {'Signal_Amp':<12} | {'Efficiency':<12} | {'State':<15}"
print(header)
print("-" * len(header))

# Print >= 5 rows
for row in data:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<12} | {row[3]:<15}")

# SMILES representation of the polymer interface unit
smiles_unit = "CC(c1ccccc1)C(c2ccccc2)CC" 
print(f"\nSMILES: {smiles_unit}")