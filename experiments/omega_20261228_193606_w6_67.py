import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Chemical Core: Atropine scaffold
smiles = "CN1[C@H]2CC[C@@H]1[C@@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)OC(=O)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Physical Simulation: Efficiency calculation for Laplace Actuator ensuring efficiency < 95%
def calculate_efficiency(force):
    base_eff = 0.85 
    return base_eff * (1 - (force * 0.05))

# Data generation without pandas
header = f"{'Step':<6} | {'Force_mN':<10} | {'Power_mW':<10} | {'Efficiency':<12} | {'Mol_Weight':<10}"
print(header)
print("-" * len(header))

data_rows = []
for i in range(1, 7):
    f = np.random.uniform(0.5, 0.9)
    p =