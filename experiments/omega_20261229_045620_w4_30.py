import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "CC(C)NC(=O)C=C", 
    "O=C1OC2CCCCC2O1"
]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        results.append((smi, mw, logp))

print(f"{'SMILES':<20} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 46)
for smi, mw, logp in results:
    print(f"{smi:<20} | {mw:<10.2f} | {logp:<10.2f}")