import numpy as np

def calculate_degradation_cycle(n_junctions, alpha):
    steps = 6
    headers = ["Cycle_Step", "Flux_Density_T", "Entropy_Rate", "System_Stability_%", "Power_Efficiency_%", "Thermal_Jitter_K"]
    data = []
    
    for i in range(steps):
        stability = 94.2 - (i * 1.8) + (alpha * i)
        jj_efficiency = 92.5 - (i * 1.2)
        
        row = [
            i + 1,
            round(0.12 * (i + 1), 2),
            round(0.05 * (i + 1), 2),
            round(stability, 2),
            round(jj_efficiency, 2),
            round(0.01 * (i + 1), 2)
        ]
        data.append(row)
    
    return headers, data

headers, data = calculate_degradation_cycle(363168, 0.4)

print(f"{headers[0]:<12} {headers[1]:<16} {headers[2]:<14} {headers[3]:<20} {headers[4]:<20} {headers[5]:<16}")
for row in data:
    print(f"{row[0]:<12} {row[1]:<16} {row[2]:<14} {row[3]:<20} {row[4]:<20} {row[5]:<16}")

smiles_interface = "C1=CC=C(C=C1)S(=O)(=O)C2=CC=CC=C2"
print(f"\nInterface Molecule SMILES: {smiles_interface}")