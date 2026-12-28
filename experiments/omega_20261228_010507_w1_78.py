import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
import sympy as sp
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=CC=C1C(C)C(=O)O"]
metrics = []

for sm in smiles_list:
    mol = Chem.MolFromSmiles(sm)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    metrics.append((sm, mw, logp))

arr = np.array([m[1] for m in metrics])
mean_mw = np.mean(arr)
z_scores = stats.zscore(arr)

x = sp.Symbol('x')
eq = sp.Eq(x**2 - int(mean_mw), 0)
solutions = sp.solve(eq, x)

G = nx.complete_graph(len(smiles_list))
centrality = nx.degree_centrality(G)

print(f"{'SMILES':<30} | {'MW':<10} | {'LogP':<8} | {'Z-Score':<8}")
print("-" * 64)
for i, (sm, mw, logp) in enumerate(metrics):
    print(f"{sm:<30} | {mw:<10.2f} | {logp:<8.2f} | {z_scores[i]:<8.2f}")