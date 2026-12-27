import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CC#N"]
data = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([smi, f"{mw:.2f}", f"{logp:.2f}"])

print(f"{'SMILES':<12} | {'MolWt':<8} | {'LogP':<6}")
print("-" * 34)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<8} | {row[2]:<6}")