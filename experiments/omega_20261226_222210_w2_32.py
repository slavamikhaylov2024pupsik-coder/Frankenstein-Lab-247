import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C(=O)N(C)C(=O)C1=N", "CC(C)CC1=CC=CC=C1C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

data = []
for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_donors = Descriptors.NumHDonors(mol)
    h_acceptors = Descriptors.NumHAcceptors(mol)
    data.append([name, round(mw, 2), round(logp, 2), h_donors, h_acceptors])

print(f"{'Molecule':<12} | {'MW':<8} | {'LogP':<8} | {'H-Donors':<10} | {'H-Acceptors':<10}")
print("-" * 58)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<8} | {row[2]:<8} | {row[3]:<10} | {row[4]:<10}")