import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import optimize
from sympy import symbols, Eq, solve

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CC(=O)OC1=CC=CC=C1C(=O)O"]
names = ["Ethanol", "Benzene", "Acetic Acid", "Ethylamine", "Aspirin"]

x = symbols('x')
eq = Eq(x**2 - 4, 0)
sol = solve(eq, x)

def objective(v):
    return v[0]**2 + v[1]**2

res = optimize.minimize(objective, [1.0, 1.0])

print(f"{'Molecule':<12} | {'MW (g/mol)':<10} | {'LogP':<6} | {'SymPy Sol':<10} | {'Opt Val':<8}")
print("-" * 58)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    opt_res = f"{res.fun:.2f}"
    print(f"{name:<12} | {mw:<10.2f} | {logp:<6.2f} | {str(sol):<10} | {opt_res:<8}")