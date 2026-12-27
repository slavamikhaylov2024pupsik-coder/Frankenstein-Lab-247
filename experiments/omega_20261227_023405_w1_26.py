import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

print(f"{'Name':<12} | {'MW (g/mol)':<12} | {'LogP':<8} | {'TPSA':<8}")
print("-" * 50)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    print(f"{name:<12} | {mw:<12.2f} | {logp:<8.2f} | {tpsa:<8.2f}")