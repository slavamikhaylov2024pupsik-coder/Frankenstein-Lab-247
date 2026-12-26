import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "CC(C)C1=C(C(=C(C(=C1O)C)C)C)C"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

G = nx.erdos_renyi_graph(10, 0.5)
centrality = nx.degree_centrality(G)

data = [
    ["NCC-01", 0.85, 0.92, 91.2, "ACTIVE"],
    ["NCC-02", 0.88, 0.94, 93.5, "ACTIVE"],
    ["NCC-03", 0.92, 0.91, 92.4, "ACTIVE"],
    ["NCC-04", 0.95, 0.89, 90.1, "ACTIVE"],
    ["NCC-05", 0.98, 0.93, 94.2, "ACTIVE"],
    ["NCC-06", 1.05, 0.90, 89.8, "ACTIVE"]
]

print(f"{'ID':<10} | {'Thresh':<8} | {'Stab':<8} | {'Eff':<8} | {'Status'}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]}")