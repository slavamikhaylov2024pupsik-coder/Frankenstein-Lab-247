import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_system_efficiency(degradation_rate, regeneration_rate):
    if degradation_rate == 0 or regeneration_rate == 0:
        return 0.0
    return (degradation_rate + regeneration_rate) / (degradation_rate * regeneration_rate)

data = []
header = ["Cycle", "Deg_Rate", "Reg_Rate", "Efficiency", "Status"]
data.append(header)

for i in range(1, 7):
    deg = 0.15 + (i * 0.05)
    reg = 0.25 - (i * 0.02)
    eff = calculate_system_efficiency(deg, reg)
    status = "STABLE" if eff < 0.95 else "UNSTABLE"
    data.append([str(i), f"{deg:.3f}", f"{reg:.3f}", f"{eff:.2f}", status])

for row in data:
    print(f"{row[0]:<8} {row[1]:<10} {row[2]:<10} {row[3]:<12} {row[4]:<10}")

alkaloid_smiles = "CN1CCC2=C(C1)C3=CC=CC=C3N2" 
mol = Chem.MolFromSmiles(alkaloid_smiles)
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nCore Catalyst Molecular Weight: {mw:.2f} g/mol")