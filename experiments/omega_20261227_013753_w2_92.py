import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

smiles_str = "CCCCCCCC[C@@H](O)CC(=O)NCCc1c[nH]cn1"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)
mean_centrality = np.mean(list(centrality.values()))

def decay(y, t, k):
    return -k * y

t = np.linspace(0, 5, 5)
sol = integrate.odeint(decay, [mw], t, args=(0.1,))

print(f"{'Metric':<20} | {'Value':<10}")
print("-" * 33)
print(f"{'Molecular Weight':<20} | {mw:<10.2f}")
print(f"{'LogP':<20} | {logp:<10.2f}")
print(f"{'Mean Centrality':<20} | {mean_centrality:<10.2f}")
print(f"{'Sim Step 1':<20} | {sol[0,0]:<10.2f}")
print(f"{'Sim Step 5':<20} | {sol[-1,0]:<10.2f}")