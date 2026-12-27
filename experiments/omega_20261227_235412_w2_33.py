import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

def objective(x):
    return x[0]**2 + x[1]**2

res = minimize(objective, [1.0, 1.0])

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CC#N"]
results = []

for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    results.append((s, round(mw, 2)))

print(f"{'SMILES':<10} | {'Molecular Weight':<16}")
print("-" * 30)
for r in results:
    print(f"{r[0]:<10} | {r[1]:<16}")