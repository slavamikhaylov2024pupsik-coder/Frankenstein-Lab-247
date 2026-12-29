import numpy as np
import networkx as nx
from scipy import linalg
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

print(f"{'Molecule':<12} | {'MW':<8} | {'LogP':<6} | {'H-Donors':<8} | {'H-Acceptors'}")
print("-" * 55)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    print(f"{name:<12} | {mw:<8.2f} | {logp:<6.2f} | {hbd:<8} | {hba}")

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
adj = nx.adjacency_matrix(G).todense()
eigvals = linalg.eigvalsh(adj)
print("-" * 55)
print(f"NetworkX Graph Max Eigenvalue: {np.max(eigvals):.4f}")
print("Simulation complete.")