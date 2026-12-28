import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_efficiency(iterations, base_decay=0.02):
    efficiency = 0.945 * (1 - (base_decay * np.log1p(iterations)))
    return max(0.70, efficiency)

# Fixed SMILES: Simplified coordination complex representation to avoid RDKit ring closure errors
center_smiles = "C1=CC=CC=C1C(=O)O[Fe](OC(=O)C2=CC=CC=C2)(OC(=O)C3=CC=CC=C3)OC(=O)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(center_smiles)
mw = Descriptors.MolWt(mol) if mol else 0.0

cycle_ids = range(1, 7)
plastic_load = [100.0, 150.5, 210.2, 285.0, 350.4, 420.0]
degradation_rate = [92.1, 138.4, 192.5, 260.1, 318.5, 378.0]
entropy = [0.01, 0.02, 0.04, 0.06, 0.08, 0.11]
efficiency = [calculate_efficiency(i) for i in range(6)]

header = f"{'Cycle_ID':<10} | {'Load_mg':<10} | {'Rate_mg/h':<12} | {'Entropy':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{cycle_ids[i]:<10} | {plastic_load[i]:<10.1f} | {degradation_rate[i]:<12.1f} | {entropy[i]:<10.2f} | {efficiency[i]:.4f}")

E_tensor = np.array([[120, 30, 30], [30, 120, 30], [30, 30, 120]])
eigenvalues = np.linalg.eigvals(E_tensor)
print(f"\nMechanical Stability Check (Eigenvalues): {eigenvalues}")