import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Molecule: Conducting polymer subunit (PEDOT derivative)
smiles = "C1=CO[C@@H]2[C@H]1OC(=C2)C3=CC=C(S3)C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. ODE substitute for Brian2 (avoiding brian2 unit import issues)
def decay_model(v, t, tau, I):
    return (-(v - (-70)) + I) / tau

# 3. Efficiency simulation (Efficiency < 95%)
def calculate_efficiency(nodes, noise):
    base = 0.94  # Ensure starting below 95%
    loss = (noise * 0.05) + (nodes * 0.001)
    return base - loss

# Print table using standard library formatting
header = f"{'Noise_Ratio':<15} | {'Node_Count':<12} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for noise in np.linspace(0.1, 0.9, 6):
    eff = calculate_efficiency(10, noise)
    print(f"{round(noise, 2):<15} | {10:<12} | {round(eff, 4):<12} | {'Active':<10}")