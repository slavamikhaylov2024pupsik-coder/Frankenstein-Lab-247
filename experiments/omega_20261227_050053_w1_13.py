import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_str = "CC(=O)NCC1=CC=C(C=C1)O" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
h_donors = Descriptors.NumHDonors(mol)

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
centrality = nx.degree_centrality(G)
avg_centrality = np.mean(list(centrality.values()))

data = [
    ["Metric", "Value", "Library"],
    ["Molecular Weight", f"{mw:.2f}", "RDKit"],
    ["LogP", f"{logp:.2f}", "RDKit"],
    ["H-Donors", str(h_donors), "RDKit"],
    ["Graph Centrality", f"{avg_centrality:.2f}", "NetworkX"]
]

for row in data:
    print(f"{row[0]:<20} | {row[1]:<10} | {row[2]:<10}")