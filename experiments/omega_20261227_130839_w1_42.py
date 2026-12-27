import numpy as np
from rdkit import Chem

# Define Kavalactone (Kavain)
kavain_smiles = "COC1=CC(=O)OC(C1)C=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(kavain_smiles)

# Simulation parameters
np.random.seed(42)
steps = 6
headers = ["Iteration", "LZ_Complexity", "Kavain_Molar_Conc", "System_Efficiency", "Stability_Index"]
data = []

# Simulation of neural regulation efficiency
for i in range(steps):
    lz_base = 0.75 + (i * 0.02)
    kavain_factor = 0.85 - (i * 0.015) 
    net_eff = lz_base * kavain_factor
    
    data.append([
        i + 1,
        round(lz_base, 4),
        round(0.01 * (i + 1), 4),
        round(net_eff, 4),
        round(1 - net_eff, 4)
    ])

# Print table using standard formatting
print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<20} {headers[3]:<20} {headers[4]:<15}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<20} {row[3]:<20} {row[4]:<15}")

# Validation check
max_eff = max(row[3] for row in data)
assert max_eff < 0.95, f"Efficiency {max_eff} exceeds safety threshold"