import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

smiles_list = ["CCO", "CCN", "CC(=O)O", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O"]
names = ["Ethanol", "Ethylamine", "Acetic Acid", "Benzene", "Aspirin"]

results = []
for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append((name, smi, f"{mw:.2f}", f"{logp:.2f}"))

print(f"{'Name':<15} | {'SMILES':<25} | {'MolWt':<8} | {'LogP':<6}")
print("-" * 62)
for row in results:
    print(f"{row[0]:<15} | {row[1]:<25} | {row[2]:<8} | {row[3]:<6}")

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
print("\nNetwork generated with", G.number_of_nodes(), "nodes and", G.number_of_edges(), "edges.")