import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
import sympy as sp
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N", "CS"]
results = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append((smi, mw, logp))

print(f"{'SMILES':<10} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 36)
for r in results:
    print(f"{r[0]:<10} | {r[1]:<10.2f} | {r[2]:<10.2f}")