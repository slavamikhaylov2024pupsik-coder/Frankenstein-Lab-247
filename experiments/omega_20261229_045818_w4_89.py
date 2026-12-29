import numpy as np
from scipy.optimize import minimize
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "Nc1nc(N)c2nc(N)nc2n1",
    "O=C1Nc2ccccc2N1c3ccccc3",
    "Cc1cc(C)c(NC(=O)c2ccc(cc2)[N+](=O)[O-])cc1"
]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        results.append((smi, mw, logp))

G = nx.complete_graph(len(results))
centrality = nx.degree_centrality(G)

print(f"{'Index':<6} | {'Molecular Weight':<18} | {'LogP':<10} | {'Centrality':<10}")
print("-" * 52)
for i, (smi, mw, logp) in enumerate(results):
    cent = centrality.get(i, 0.0)
    print(f"{i:<6} | {mw:<18.4f} | {logp:<10.4f} | {cent:<10.4f}")

dummy_opt = minimize(lambda x: x[0]**2, [1.0], method='BFGS')
print(f"Optimization check: {dummy_opt.success}")