import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CC(=O)Oc1ccccc1C(=O)O"]
names = ["Ethanol", "Benzene", "Acetic Acid", "Ethylamine", "Aspirin"]

print(f"{'Name':<15} | {'MolWt':<8} | {'LogP':<8} | {'H-Donors':<8} | {'H-Acceptors':<11}")
print("-" * 65)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_don = Descriptors.NumHDonors(mol)
    h_acc = Descriptors.NumHAcceptors(mol)
    print(f"{name:<15} | {mw:<8.2f} | {logp:<8.2f} | {h_don:<8d} | {h_acc:<11d}")