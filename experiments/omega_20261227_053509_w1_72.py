from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import numpy as np
from scipy import stats
import sympy as sp
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CN"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]

print("Index | SMILES   | MW     | LogP   | TPSA")
print("-" * 40)
for i, m in enumerate(mols):
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = Descriptors.TPSA(m)
    print(f"{i:<5} | {smiles_list[i]:<8} | {mw:.2f} | {logp:.2f} | {tpsa:.2f}")

arr = np.array([Descriptors.MolWt(m) for m in mols])
print("-" * 40)
print(f"Mean MW: {arr.mean():.2f}")