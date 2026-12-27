import numpy as np
from scipy.constants import physical_constants
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CCN", "CN"]
results = []

for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_acc = Descriptors.NumHAcceptors(mol)
    results.append([idx, smi, round(mw, 2), round(logp, 2), h_acc])

print("ID | SMILES | MolWt | LogP | H-Acc")
print("-" * 35)
for r in results:
    print(f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]}")