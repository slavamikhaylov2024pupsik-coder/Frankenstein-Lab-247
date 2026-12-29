import numpy as np
import networkx as nx
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_molecule = "CCCCCCCCCCCCCCCCCOCC(COP(=O)(O)OCC(N)C(=O)O)O"
mol = Chem.MolFromSmiles(smiles_molecule)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
n_neurons = 100
time_steps = 500
dt = 0.1
v = np.random.rand(n_neurons) * 0.5
spike_counts = 0

for _ in range(time_steps):
    noise = np.random.randn(n_neurons) * 0.5
    v += ((-v + noise) / 10.0) * dt
    spikes = v > 1.0
    spike_counts += np.sum(spikes)

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
avg_degree = np.mean([d for n, d in G.degree()])

print(f"{'Metric':<25} | {'Value':<15}")
print("-" * 43)
print(f"{'Molecular Weight':<25} | {mw:<15.2f}")
print(f"{'LogP':<25} | {logp:<15.2f}")
print(f"{'Total Spikes':<25} | {int(spike_counts):<15}")
print(f"{'Network Nodes':<25} | {G.number_of_nodes():<15}")
print(f"{'Avg Degree':<25} | {avg_degree:<15.2f}")