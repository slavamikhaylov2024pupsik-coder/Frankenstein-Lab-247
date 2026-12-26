import numpy as np
from rdkit import Chem

def calculate_efficiency(ions_adsorbed, degradation_rate):
    base_val = 0.98
    entropy_penalty = (ions_adsorbed * 0.002) + (degradation_rate * 0.05)
    return max(0.80, min(0.94, base_val - entropy_penalty))

data = []
for i in range(1, 7):
    ions = 5 * i
    deg = 0.1 * i
    eff = calculate_efficiency(ions, deg)
    data.append([i, ions, deg, round(eff * 100, 2), "Active"])

header = f"{'Node_ID':<10} {'Ion_Load':<12} {'Deg_Idx':<10} {'Eff_Pct':<10} {'Status':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<10.1f} {row[3]:<10.2f} {row[4]:<10}")

interface_smiles = "OC(=O)CCCCCCCCCCCCCCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(interface_smiles)
if mol:
    print(f"\nCore Molecular Interface: {Chem.MolToMolBlock(mol)[:100].strip()}...")

K_constant = 0.045
v_th = 1.0 + (K_constant * 12.5)
print(f"\nDynamic Threshold Potential: {v_th:.4f} V")