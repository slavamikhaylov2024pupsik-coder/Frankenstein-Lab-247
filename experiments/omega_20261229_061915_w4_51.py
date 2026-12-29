import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

smiles_polymer = "CC(C)(C1=CC=C(OC2CC(O)CO2)C=C1)C1=CC=C(OC2CC(O)CO2)C=C1"
mol = Chem.MolFromSmiles(smiles_polymer)

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
h_donors = Descriptors.NumHDonors(mol)
h_acceptors = Descriptors.NumHAcceptors(mol)
rot_bonds = Descriptors.NumRotatableBonds(mol)

results = [
    ("Molecular Weight", mw),
    ("LogP", logp),
    ("H-Donors", h_donors),
    ("H-Acceptors", h_acceptors),
    ("Rotatable Bonds", rot_bonds)
]

print(f"{'Descriptor':<20} | {'Value':<10}")
print("-" * 33)
for desc, val in results:
    print(f"{desc:<20} | {val:<10.2f}")