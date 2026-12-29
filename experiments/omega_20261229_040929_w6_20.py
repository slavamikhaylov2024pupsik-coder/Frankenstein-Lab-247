import numpy as np
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CCOCC"]
results = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    results.append((smi, mw))

print(f"{'SMILES':<12} | {'Molecular Weight':<16}")
print("-" * 32)
for smi, mw in results:
    print(f"{smi:<12} | {mw:<16.2f}")