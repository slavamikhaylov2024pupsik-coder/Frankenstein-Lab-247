import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N", "CC(=O)OC1=CC=CC=C1C(=O)O"]
x = sp.Symbol('x')
poly = x**2 - 5*x + 6
roots = sp.solve(poly, x)

def objective(v):
    return v[0]**2 + v[1]**2

res = opt.minimize(objective, [1.0, 1.0])

print(f"{'Index':<6} | {'SMILES':<25} | {'MW':<10} | {'LogP':<10}")
print("-" * 55)

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        print(f"{i:<6} | {smi:<25} | {mw:<10.2f} | {logp:<10.2f}")

print("-" * 55)
print(f"Optimization Result: {res.fun:.5f}")
print(f"SymPy Roots: {roots}")