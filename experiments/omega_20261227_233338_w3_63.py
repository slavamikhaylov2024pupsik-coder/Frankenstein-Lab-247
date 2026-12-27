import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import os
os.environ['BRIAN_SETUP_EXEC_PATH'] = '/tmp'
import brian2 as b2

smiles = "CCCCCCCC(=O)OC[C@H](COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

def network_ode(t, y, A):
    return -np.dot(A, y)

A = nx.adjacency_matrix(G).toarray().astype(float)
y0 = np.ones(10)
sol = solve_ivp(network_ode, [0, 1], y0, args=(A,))

net_b2 = b2.NeuronGroup(10, 'dv/dt = -v / (10*ms) : 1', method='exact')
b2.run(10 * b2.ms)

print("ID | MW      | LogP  | Degree Centrality | Final Conc")
print("-" * 55)
for i in range(5):
    node_id = list(centrality.keys())[i]
    cent = centrality[node_id]
    conc = sol.y[i, -1]
    print(f"{i:<2} | {mw:<7.2f} | {logp:<5.2f} | {cent:<17.3f} | {conc:<10.3f}")