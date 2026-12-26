import numpy as np
from rdkit import Chem

# Physics: Polymer Aging / Reaction Efficiency Model
def calculate_efficiency(aging_factor, ion_concentration):
    base_reactivity = 0.85
    return base_reactivity * (1 - (0.05 * aging_factor)) + (ion_concentration * 0.02)

# Data Construction Table
data = {
    "Node_ID": ["BPST_01", "BPST_02", "BPST_03", "BPST_04", "BPST_05", "BPST_06"],
    "Aging_Factor": [0.8, 0.75, 0.9, 0.6, 0.85, 0.95],
    "Metal_Dopant_mM": [1.2, 1.5, 0.9, 2.0, 1.1, 0.8],
    "Spike_Prob": [0.91, 0.93, 0.89, 0.94, 0.90, 0.88],
    "Degradation_Rate": [0.04, 0.03, 0.05, 0.02, 0.04, 0.06]
}

header = f"{'Node_ID':<10} | {'Aging':<8} | {'Dopant':<8} | {'Spike':<8} | {'Degradation':<10}"
print(header)
print("-" * len(header))
for i in range(len(data["Node_ID"])):
    print(f"{data['Node_ID'][i]:<10} | {data['Aging_Factor'][i]:<8.2f} | {data['Metal_Dopant_mM'][i]:<8.2f} | {data['Spike_Prob'][i]:<8.2f} | {data['Degradation_Rate'][i]:<10.2f}")

# SMILES representation of the reactive interface polymer block
polymer_smiles = "O=C(OCC(=O)O)C1=CC=C(C=C1)C(=O)O"
mol = Chem.MolFromSmiles(polymer_smiles)
if mol:
    print(f"\nInterface Molecule Validated: {Chem.MolToMolBlock(mol)[:50]}...")