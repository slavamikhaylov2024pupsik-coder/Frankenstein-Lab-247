import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Structure
smiles = "c1ccc(cc1)Nc2ccc(cc2)N"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Efficiency Simulation
def calculate_efficiency(nodes, weight):
    base = 0.94
    loss = (nodes * 0.005) + (weight / 10000)
    return max(0.60, base - loss)

# 3. Table Generation
header = f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Mol_Mass_u':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    eff = calculate_efficiency(i, mol_weight)
    voltage = i * 12.5
    print(f"{i:<10} | {voltage:<12.1f} | {mol_weight:<12.2f} | {eff:<10.4f}")

print("\nProjection Formula: P_3d = \int_{\Omega} \Psi_{11D}(\mathbf{x}) e^{-i \mathbf{k} \cdot \mathbf{r}} d\Omega")