import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Fixed SMILES for Chitosan monomer (D-glucosamine unit)
monomer_smiles = "NC1C(O)C(O)C(OC2OC(CO)C(O)C(O)C2O)C(CO)O1"
mol = Chem.MolFromSmiles(monomer_smiles)
mw = Descriptors.MolWt(mol)

# Simulation parameters
time_steps = 6
degradation_rate = 0.08
regeneration_rate = 0.06
efficiency_base = 0.92

data = []
current_integrity = 1.0

for t in range(time_steps):
    integrity_loss = current_integrity * degradation_rate
    regeneration_gain = (1 - current_integrity) * regeneration_rate
    current_integrity = current_integrity - integrity_loss + regeneration_gain
    # Efficiency < 95% constraint
    current_efficiency = min(0.949, efficiency_base * (1 - (integrity_loss * 0.5)))
    data.append([t, round(current_integrity, 4), round(current_efficiency, 4), round(mw, 2)])

print("--- SYSTEM STABILITY MATRIX ---")
print(f"{'Cycle':<8} | {'Integrity':<12} | {'Efficiency':<12} | {'Mass (Da)':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10}")

print("\n--- SYSTEM SUMMARY ---")
print(f"Molecular weight of monomer: {mw:.2f} g/mol")
print("Physics: Negative feedback loop between mass loss and biocatalytic regeneration.")