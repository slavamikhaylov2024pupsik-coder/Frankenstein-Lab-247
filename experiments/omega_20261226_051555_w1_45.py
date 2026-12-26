import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def system_dynamics(steps=6):
    data = []
    for i in range(steps):
        stress = np.random.uniform(0.1, 0.9)
        stiffness = 1.0 - (0.15 * i)
        fluidity = 0.05 + (0.12 * i)
        efficiency = 0.94 - (0.02 * i) 
        
        status = "Stable_Cycle" if i < 5 else "Phase_Transition"
        data.append((i, round(0.1 * i, 2), round(stiffness, 3), round(fluidity, 3), round(efficiency, 3), status))
    return data

results = system_dynamics()

header = f"{'Step':<6} | {'Entropy_Level':<15} | {'Rigidity_Index':<14} | {'Fluidity_Index':<14} | {'System_Efficiency':<17} | {'Status':<16}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<6} | {row[1]:<15} | {row[2]:<14} | {row[3]:<14} | {row[4]:<17} | {row[5]:<16}")

smiles_linker = "SS(=O)(=O)CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles_linker)
mw = Descriptors.ExactMolWt(mol) if mol else 0.0
print(f"\nTarget Molecule SMILES: {smiles_linker} (MW: {mw:.2f})")