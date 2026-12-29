import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "C1=CC(=C(C=C1C=O)O)OC",
    "CCO",
    "CC(=O)O"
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
for r in results:
    print(f"{r[0]:<35} | {r[1]:<10.2f} | {r[2]:<10.2f}")

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)
print("\nNetworkX Graph Centrality (first 5 nodes):")
for node in list(centrality.keys())[:5]:
    print(f"Node {node}: {centrality[node]:.2f}")