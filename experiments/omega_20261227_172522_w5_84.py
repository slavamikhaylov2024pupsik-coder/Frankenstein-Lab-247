import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Parameters for degradation simulation
degradation_rate = 0.042 

def calculate_efficiency(step):
    # Efficiency capped below 95% as per requirements
    entropy_penalty = 1 - (np.exp(-degradation_rate * step) * 0.05)
    return 94.9 * entropy_penalty

steps = np.arange(1, 7)
header = f"{'Cycle':<8} | {'Entropy':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency':<12} | {'Status'}"
print(header)
print("-" * len(header))

for s in steps:
    eff = calculate_efficiency(s)
    entropy = round(degradation_rate * s, 4)
    rigidity = round(0.85 + (s * 0.02), 3)
    fluidity = round(0.15 / s, 3)
    status = "STABLE" if eff > 90 else "DEGRADING"
    print(f"{s:<8} | {entropy:<10} | {rigidity:<10} | {fluidity:<10} | {eff:<12.2f} | {status}")

# SMILES for sacrificial polymer
smiles = "O=C(O)CCCCC(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nMolecular weight of monomer unit: {mw:.2f} g/mol")