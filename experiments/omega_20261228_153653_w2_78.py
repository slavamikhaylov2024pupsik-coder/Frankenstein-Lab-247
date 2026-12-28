import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

# Constants for Phys-Degradation Cycle
k_degrade = 0.023 

def simulate_cycle(steps=10):
    headers = ["Time", "Stiffness", "Entropy_Delta", "Energy_J", "State_Rigid", "Stability"]
    data = []
    e = 0.5 
    for t in range(steps):
        degradation = np.random.normal(0.1, 0.01) * k_degrade
        e_harvest = degradation * 0.85 
        e = (e - degradation) + (e_harvest * 0.4) 
        
        data.append([
            t,
            round(e, 4),
            round(degradation, 4),
            round(e_harvest, 4),
            e > 0.3,
            round(0.92 - (degradation * 0.1), 4)
        ])
    return headers, data

headers, rows = simulate_cycle(6)

# Print formatted table
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<14} | {headers[3]:<9} | {headers[4]:<12} | {headers[5]:<9}")
print("-" * 80)
for row in rows:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<14} | {row[3]:<9} | {str(row[4]):<12} | {row[5]:<9}")