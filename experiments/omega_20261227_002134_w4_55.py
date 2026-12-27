import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular & Interface Analysis (RDKit)
smiles_list = ['O=C(O)c1ccc(O)cc1', 'C=C(Cl)C', 'CCCCCc1ccc(O)cc1', 'CCO', 'CC(=O)OC1=CC=CC=C1C(=O)O']
mol_metrics = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_metrics.append((s, mw, logp))

# 2. Network Topology (NetworkX)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
centrality = nx.degree_centrality(G)
avg_centrality = np.mean(list(centrality.values()))

# 3. Numerical Integration (SciPy)
def decay(y, t, k):
    return -k * y

t = np.linspace(0, 10, 5)
sol = integrate.odeint(decay, [100.0], t, args=(0.3,))

# 4. Print results in a structured table (>= 5 rows)
print(f"{'SMILES':<30} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 56)
for s, mw, logp in mol_metrics:
    print(f"{s:<30} | {mw:<10.2f} | {logp:<10.2f}")
print("-" * 56)
print(f"Network Avg Degree Centrality: {avg_centrality:.4f}")
print(f"Final ODE Integration Value:   {sol[-1][0]:.4f}")