import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize
import networkx as nx

# 1. Molecular analysis of PFOA linker (D1)
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfoa_smiles)
mol_weight = Descriptors.MolWt(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Network topology simulation
G = nx.erdos_renyi_graph(100, 0.05, seed=42)
centrality = nx.degree_centrality(G)
mean_centrality = sum(centrality.values()) / len(centrality)

# 3. Calculation of degradation efficiency
def degradation_efficiency(params):
    k_ads, k_elec = params
    efficiency = 100.0 * (1.0 - np.exp(-k_ads * 0.05) * np.cos(k_elec * 0.1))
    return -efficiency

res = minimize(degradation_efficiency, [1.2, 0.5])
opt_k = res.x

# 4. Output results table
print(f"{'Parameter':<20} | {'Value':<10}")
print("-" * 35)
print(f"{'Mol Weight':<20} | {mol_weight:<10.2f}")
print(f"{'TPSA':<20} | {tpsa:<10.2f}")
print(f"{'Mean Centrality':<20} | {mean_centrality:<10.4f}")
print(f"{'Opt k_ads':<20} | {opt_k[0]:<10.4f}")
print(f"{'Opt k_elec':<20} | {opt_k[1]:<10.4f}")
print(f"{'Efficiency':<20} | {abs(res.fun):<10.2f}%")