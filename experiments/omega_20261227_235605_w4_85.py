import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N"]
data = []

for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([s, mw, logp])

print(f"{'SMILES':<12} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 38)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<10.2f} | {row[2]:<10.2f}")