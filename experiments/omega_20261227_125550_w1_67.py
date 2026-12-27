import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_self_healing_network(nodes=100, entropy_factor=0.2):
    G = nx.erdos_renyi_graph(nodes, 0.1)
    edges = list(G.edges())
    damage_count = int(len(edges) * entropy_factor)
    damaged_edges = np.random.choice(len(edges), damage_count, replace=False)
    
    for idx in damaged_edges:
        G.remove_edge(*edges[idx])
    
    efficiency = (len(G.edges()) / len(edges)) * (1 - entropy_factor)
    return efficiency

results = []
for i in range(1, 7):
    eff = simulate_self_healing_network(nodes=100, entropy_factor=0.05 * i)
    results.append((i, 0.05 * i, round(eff, 4)))

print(f"{'Cycle':<10} | {'Entropy':<10} | {'Efficiency':<10}")
print("-" * 35)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.4f}")

smiles_dnp = "O=C(NC1=CC=C(S-S)C=C1)OCC(O)COC2=CC=C(C)C=C2"
mol = Chem.MolFromSmiles(smiles_dnp)
print(f"\nSMILES Core: {smiles_dnp}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")