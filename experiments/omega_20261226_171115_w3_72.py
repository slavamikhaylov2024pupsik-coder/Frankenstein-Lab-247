import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_akd_core():
    data = []
    headers = ["State_Index", "Kernel_Force", "Plasticity_Gain", "Energy_Efficiency", "Barrier_Height", "Status"]
    
    for i in range(8):
        k_force = np.random.uniform(0.1, 0.9)
        p_gain = 1.0 - (k_force * 0.1)
        efficiency = 92.4 - (i * 0.5)
        barrier = 0.2 + (i * 0.05)
        data.append([i, round(k_force, 4), round(p_gain, 4), round(efficiency, 2), round(barrier, 4), "ACTIVE"])
        
    return headers, data

headers, rows = simulate_akd_core()

print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<15} | {headers[3]:<18} | {headers[4]:<15} | {headers[5]:<6}")
print("-" * 105)
for row in rows:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<15} | {row[3]:<18} | {row[4]:<15} | {row[5]:<6}")

smiles = "C1=CC=CC=C1-N(C(=O)C)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nCore Molecular Scaffold SMILES: {smiles}")
    print(f"Molecular Weight: {round(Descriptors.MolWt(mol), 2)} g/mol")