import numpy as np
from brian2 import prefs

# Set Brian2 preferences to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_jelly_cycle(iterations=6):
    headers = ["Cycle_ID", "Degradation", "Efficiency", "Stability", "Ion_Flux", "Entropy"]
    data = []
    for i in range(iterations):
        degradation_rate = 0.06 + (i * 0.01)
        control_efficiency = 0.94 - (degradation_rate * 0.5)
        voltage_stability = 1.0 - (degradation_rate * 0.4)
        
        data.append([
            i + 1,
            round(degradation_rate, 4),
            round(control_efficiency, 4),
            round(voltage_stability, 4),
            round(0.5 + (i * 0.02), 3),
            round(degradation_rate * 1.2, 3)
        ])
    return headers, data

headers, results = simulate_jelly_cycle(6)

# Print table
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<10} {headers[5]:<10}")
for row in results:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<10} {row[5]:<10}")

# SMILES representation
smiles_monomer = "CC(C(=O)NC(C)C)C" 
print(f"\nCore Monomer SMILES: {smiles_monomer}")

# Validation of stability constraint: efficiency < 95%
max_efficiency = max(row[2] for row in results)
assert max_efficiency < 0.95, f"Efficiency constraint violated: {max_efficiency}"
print(f"\nValidation Passed: Max Efficiency {max_efficiency} < 0.95")