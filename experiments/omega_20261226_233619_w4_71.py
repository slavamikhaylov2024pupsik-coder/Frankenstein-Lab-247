import numpy as np
import networkx as netx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CC#N"]
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([i, smi, mw, logp])

print("ID | SMILES   | MolWt  | LogP")
print("-" * 30)
for row in data:
    print(f"{row[0]}  | {row[1]:<8} | {row[2]:.2f} | {row[3]:.2f}")