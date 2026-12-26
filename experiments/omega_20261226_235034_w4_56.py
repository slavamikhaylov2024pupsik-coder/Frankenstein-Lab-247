import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from sympy import symbols, solve
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CC#N"]
data = []

for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append((s, mw, logp))

print(f"{'SMILES':<10} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 36)
for item in data:
    print(f"{item[0]:<10} | {item[1]:<10.2f} | {item[2]:<10.2f}")