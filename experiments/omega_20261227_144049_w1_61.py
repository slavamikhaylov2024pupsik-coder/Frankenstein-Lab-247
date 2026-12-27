import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation of degradation-driven structural restoration
# PFAS (PFOA) interaction with UV-aged Polystyrene
def calculate_efficiency(concentration_mg_L):
    # Efficiency is limited by polymer entropy and toxin adsorption saturation
    # Energy from degradation = concentration * alpha
    # Restoration rate = beta * sqrt(energy)
    alpha = 0.85
    beta = 0.92
    raw_efficiency = alpha * (1 - np.exp(-concentration_mg_L * 0.1)) * beta
    return round(raw_efficiency, 4)

concentrations = [1.0, 2.5, 5.0, 7.5, 10.0, 15.0]

print(f"{'Conc_mgL':<12} | {'Efficiency':<12} | {'Status':<10}")
print("-" * 40)

for c in concentrations:
    eff = calculate_efficiency(c)
    status = "Stable" if eff < 0.95 else "Critical"
    print(f"{c:<12} | {eff:<12} | {status:<10}")

# SMILES representation of the target polymer segment (Polystyrene-derivative)
# C8H8 unit with oxidative cross-linking site
p_styrene_smiles = "CC(C1=CC=CC=C1)C"
mol = Chem.MolFromSmiles(p_styrene_smiles)
if mol:
    print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")