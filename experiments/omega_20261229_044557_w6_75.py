import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=CC=C1C(=O)O"]

data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([smi, mw, logp])

print("SMILES | Molecular Weight | LogP")
print("-" * 40)
for row in data:
    print(f"{row[0]} | {row[1]:.2f} | {row[2]:.2f}")