import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# Generate a small molecular graph network using RDKit and NetworkX
smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CN=C=O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in molecules]

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
degrees = dict(G.degree())

# Simulate some physical/chemical metrics
np.random.seed(42)
energies = np.random.uniform(10.0, 50.0, size=5) * const.kilo * const.Avogadro / 1000

print(f"{'Index':<6}{'SMILES':<12}{'MolWt':<10}{'Degree':<8}{'Energy(kJ/mol)':<15}")
print("-" * 51)
for i in range(5):
    print(f"{i:<6}{smiles_list[i]:<12}{mw_list[i]:<10.2f}{degrees[i]:<8}{energies[i]:<15.2f}")