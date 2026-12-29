import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats

smiles_list = [
    "C(C(=O)O)(C(F)(F)F)(F)F",
    "C1=CC=C(C=C1)C(C)C",
    "C(=O)(C(F)(F)F)O",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CCO"
]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        results.append((smi, mw, logp))

print(f"{'SMILES':<30} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 56)
for r in results:
    print(f"{r[0]:<30} | {r[1]:<10.2f} | {r[2]:<10.2f}")

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
centrality = nx.degree_centrality(G)
mean_cent = np.mean(list(centrality.values()))
print("-" * 56)
print(f"Graph mean degree centrality: {mean_cent:.4f}")