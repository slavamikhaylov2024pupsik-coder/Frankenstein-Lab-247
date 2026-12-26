import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

smiles_list = [
    "CCO",  
    "c1ccccc1",  
    "CC(=O)OC1=CC=CC=C1C(=O)O",  
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  
    "CC(=O)NC1=CC=C(O)C=C1"
]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        results.append((smi, mw, logp))

print(f"{'SMILES':<35} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 61)
for smi, mw, logp in results:
    print(f"{smi:<35} | {mw:<10.2f} | {logp:<10.2f}")