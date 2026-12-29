import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "CC(=O)Oc1ccccc1C(=O)O", 
    "CCCCCCCCCCCC[Cu]CC",     
    "C1=CC=C(C=C1)[N+](=O)[O-]" 
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]
logp_vals = [Descriptors.MolLogP(m) for m in mols]

G = nx.erdos_renyi_graph(100, 0.05)
clustering_dict = nx.clustering(G)
mean_clustering = np.mean(list(clustering_dict.values()))

results = []
for i in range(len(smiles_list)):
    results.append([i+1, smiles_list[i], mw_vals[i], logp_vals[i], mean_clustering])

print(f"{'Index':<6} | {'SMILES':<25} | {'MolWt':<10} | {'MolLogP':<10} | {'Clustering':<10}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<25} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f}")