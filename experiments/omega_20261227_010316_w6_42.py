import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x)
integral_val = float(integrate.quad(lambda val: np.sin(val) * np.exp(-val), 0, np.pi)[0])

results = []
for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append((name, f"{mw:.2f}", f"{logp:.2f}", f"{integral_val:.4f}"))

print(f"{'Molecule':<12} | {'MW':<8} | {'LogP':<8} | {'Integral':<8}")
print("-" * 46)
for r in results:
    print(f"{r[0]:<12} | {r[1]:<8} | {r[2]:<8} | {r[3]:<8}")