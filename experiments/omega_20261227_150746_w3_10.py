import numpy as np
import scipy.stats as stats

def simulate_system():
    # Parameters
    n_cycles = 6
    
    headers = ["Cycle", "Degradation_Rate", "Energy_Efficiency", "Structural_Stability", "Spike_Output", "Entropy_Delta"]
    table = []
    
    for i in range(1, n_cycles + 1):
        degradation_rate = 0.05 * i
        # Efficiency kept below 95% threshold as requested
        energy_yield = 0.94 - (degradation_rate * 0.15)
        stability = 1.0 - (degradation_rate * 0.2)
        
        row = [
            i,
            round(degradation_rate, 3),
            round(energy_yield, 3),
            round(stability, 3),
            int(500 * energy_yield),
            round(0.12 * i, 2)
        ]
        table.append(row)
    
    return headers, table

headers, data = simulate_system()

# Print formatted table
print(f"{headers[0]:<8} {headers[1]:<18} {headers[2]:<18} {headers[3]:<22} {headers[4]:<14} {headers[5]:<14}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<18} {row[2]:<18} {row[3]:<22} {row[4]:<14} {row[5]:<14}")

# SMILES representation
smiles_linker = "CC(=O)OCC(=O)O" 
print(f"\nTarget Molecule SMILES: {smiles_linker}")