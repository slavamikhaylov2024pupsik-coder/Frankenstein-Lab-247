import numpy as np
from scipy.optimize import minimize
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CCC"]
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    G = nx.cycle_graph(i + 3)
    centrality = nx.degree_centrality(G)
    avg_cent = sum(centrality.values()) / len(centrality)
    
    res = minimize(lambda x: (x[0] - mw/100)**2, [1.0], method='Nelder-Mead')
    opt_val = res.x[0]
    
    data.append([smi, f"{mw:.2f}", f"{logp:.2f}", len(G.nodes), f"{opt_val:.4f}"])

print(f"{'SMILES':<10} | {'MolWt':<8} | {'LogP':<6} | {'Nodes':<5} | {'Optimized':<9}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<6} | {row[3]:<5} | {row[4]:<9}")