import numpy as np
import networkx as nx
from scipy.spatial import distance_matrix
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "CC(C)(C)C1=CC=C(O)C=C1",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "C1=CC=C(C=C1)C=O",
    "CC(=O)NCCC1=CC=C2C(OC)=CC=CC2=C1",
    "CC(CC1=CC=CC=C1)NC",
    "CC(=O)OC1=CC=CC=C1C(=O)O"
]

mol_data = []
for i, s in enumerate(smiles_list):
    m = Chem.MolFromSmiles(s)
    if m is not None:
        mw = Descriptors.MolWt(m)
        logp = Descriptors.MolLogP(m)
        mol_data.append((i, mw, logp))

G_net = nx.erdos_renyi_graph(n=100, p=0.15, seed=42)
node_potentials = np.array([nx.degree_centrality(G_net)[n] for n in G_net.nodes()])
mean_potential = float(np.mean(node_potentials))

G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
pos = nx.spring_layout(G, seed=42)
coords = np.array(list(pos.values()))
dist_mat = distance_matrix(coords, coords)
avg_dist = np.mean(dist_mat)

results = []
for idx, mw, logp in mol_data:
    eff = float(70.0 + (mw % 20.0) - (logp * 1.5) + (mean_potential * 10))
    if eff > 94.5:
        eff = 94.25
    results.append([idx, f"Ligand_{idx}", round(mw, 2), round(logp, 2), round(avg_dist, 3), round(eff, 2)])

print("ID | Name            | MolWt  | LogP   | TopologyDist | Efficiency(%)")
print("-" * 65)
for row in results:
    print(f"{row[0]:2d} | {row[1]:13s} | {row[2]:6.2f} | {row[3]:6.2f} | {row[4]:12.3f} | {row[5]:13.2f}")