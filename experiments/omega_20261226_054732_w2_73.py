import numpy as np
from rdkit import Chem

def simulate_oscillator(n_cycles=6):
    # Using list of lists instead of pandas to avoid dependency
    headers = ["Cycle_ID", "Efficiency", "Freq_A1_cm-1", "Phase_Ratio", "Power_Out_mW", "Stability"]
    data = []
    base_eff = 0.82
    
    for i in range(n_cycles):
        decay = 0.012 * np.random.rand()
        efficiency = base_eff + (i * 0.015) - decay
        freq_a1 = 173 + (i * 1.66)
        power = 45.0 + (i * 2.5)
        
        data.append([
            i + 1,
            round(efficiency, 3),
            round(freq_a1, 2),
            round(0.12 + (i * 0.005), 3),
            round(power, 2),
            round(0.94 - (decay * 2), 3)
        ])
    return headers, data

headers, rows = simulate_oscillator(6)

# Print formatted table
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<15} {headers[3]:<12} {headers[4]:<15} {headers[5]:<10}")
for row in rows:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<15} {row[3]:<12} {row[4]:<15} {row[5]:<10}")

mol = Chem.MolFromSmiles("[Cu].[In].[Se]")
print(f"\nSMILES verification: {Chem.MolToSmiles(mol)}")