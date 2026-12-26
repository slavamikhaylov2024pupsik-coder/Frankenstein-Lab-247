import numpy as np
from rdkit import Chem

def calculate_system_state(intensity, degradation_rate):
    loss = (intensity * 0.05) * (1 - degradation_rate)
    efficiency = 0.98 - loss
    return efficiency

intensities = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
results = []

for i in intensities:
    deg = min(0.9, i * 0.08)
    eff = calculate_system_state(i, deg)
    results.append((i, deg, eff))

print(f"{'Intensity_TW':<15} | {'Degradation':<15} | {'Efficiency':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<15.4f} | {row[2]:<15.4f}")

# Corrected SMILES: Removed invalid aromaticity markers and fixed ring closure
smiles_polymer = "CC(C(=O)O)OC(=O)C(C)O.OC1OC(C(O)C1O)C(=O)O"
mol = Chem.MolFromSmiles(smiles_polymer)

if mol:
    print(f"\nActive Interface Molecule (SMILES): {smiles_polymer}")
    mw = sum(atom.GetMass() for atom in mol.GetAtoms())
    print(f"Molecular Weight: {mw:.2f} g/mol")
else:
    print("\nError: Molecule could not be parsed.")