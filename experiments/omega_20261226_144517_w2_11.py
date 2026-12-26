import numpy as np

# Constants for Entropy-Rigidity Cycle
time_steps = 10
decay_rate = 0.08
energy_input = 100.0

def simulate_cycle(steps):
    data = []
    current_rigidity = 10.0
    for t in range(steps):
        degradation = energy_input * decay_rate
        rigidity = (current_rigidity * 0.9) + (degradation * 0.15)
        efficiency = (rigidity / energy_input) * 100 * 0.92
        
        data.append([
            t,
            round(degradation, 2),
            round(rigidity, 2),
            round(efficiency, 2),
            "Stable" if efficiency < 95 else "Critical"
        ])
        current_rigidity = rigidity
    return data

results = simulate_cycle(6)

# Print table using standard formatting
header = f"{'Step':<6} | {'Degradation':<12} | {'Rigidity':<10} | {'Efficiency':<12} | {'Status':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<12} | {row[2]:<10} | {row[3]:<12} | {row[4]:<8}")

smiles_monomer = "C=CC(=O)OCC(O)CN1C=NC=N1" 
print(f"\nCore Polymer SMILES: {smiles_monomer}")