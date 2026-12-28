import numpy as np

def simulate_degradation_cycle(n_cycles=6):
    # Headers for the table
    headers = ["Cycle", "Integrity", "Efficiency", "Degradation", "Bifurcation", "State"]
    data = []
    
    stability = 1.0
    efficiency = 0.94
    
    for i in range(1, n_cycles + 1):
        degradation = 0.02 * i
        recovery = 0.015 * i
        efficiency = 0.94 - degradation + recovery
        stability = 1.0 - (degradation / 2)
        
        row = [
            i,
            round(stability, 4),
            round(efficiency, 4),
            round(degradation, 4),
            "Active" if i % 2 == 0 else "None",
            "Stable_Flux"
        ]
        data.append(row)
    
    return headers, data

headers, rows = simulate_degradation_cycle(6)

# Print formatted table without pandas
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<12} | {headers[4]:<12} | {headers[5]:<12}")
print("-" * 75)
for row in rows:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12} | {row[4]:<12} | {row[5]:<12}")

smiles = "[As]1[In]2[As]1[In]2"
print(f"\nActive Molecule Core (SMILES): {smiles}")