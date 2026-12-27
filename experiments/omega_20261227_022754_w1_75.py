import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Chemical validation of the degrading-rigid matrix (PMMA-derived backbone with labile bonds)
smiles_list = [
    "CC(C)(C(=O)OC)C", # Base monomer unit (Rigid A)
    "CC(C)(C(=O)O[O.])C", # Radical degradation state (Fluid/Reactive non-A)
    "CC(C)(C(=O)OCC[N+](C)(C)C)C" # Conductive ionic interface byproduct
]

print("--- RDKIT MOLECULAR ANALYSIS ---")
table_data = []
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    table_data.append((idx+1, smi, round(mw, 2), round(logp, 2), round(tpsa, 2)))

print(f"{'ID':<4} | {'SMILES':<28} | {'MolWt':<8} | {'LogP':<6} | {'TPSA':<6}")
print("-" * 65)
for row in table_data:
    print(f"{row[0]:<4} | {row[1]:<28} | {row[2]:<8} | {row[3]:<6} | {row[4]:<6}")

# 2. Physics Simulation: Degradation-Coupled Impedance and Signal Efficiency Cycle
print("\n--- DYNAMIC DEGRADATION-FUSION CYCLE SIMULATION ---")
time_steps = 10
degradation_rate = 0.08
repair_rate = 0.05

t_array = np.arange(0, time_steps, 1)
rigidity = np.exp(-degradation_rate * t_array)
fluidity = 1.0 - rigidity
conductivity = fluidity * 0.85 + (1.0 - fluidity) * 0.30
efficiency = 100.0 * (1.0 - np.abs(rigidity - fluidity) * 0.15) * 0.91 # capped < 95%

sim_table = []
for t, r, f, c, e in zip(t_array, rigidity, fluidity, conductivity, efficiency):
    sim_table.append((int(t), round(r, 3), round(f, 3), round(c, 3), round(e, 2)))

print(f"{'Time':<6} | {'Rigidity (A)':<12} | {'Fluidity (~A)':<13} | {'Conductivity':<12} | {'Efficiency %':<12}")
print("-" * 65)
for row in sim_table:
    print(f"{row[0]:<6} | {row[1]:<12} | {row[2]:<13} | {row[3]:<12} | {row[4]:<12}")

# 3. NetworkX Topological Mapping of the Neuro-Interface Bridge
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
for u, v, data in G.edges(data=True):
    data['weight'] = float(np.random.uniform(0.1, 0.9))

print("\n--- NETWORKX TOPOLOGY BRIDGE METRICS ---")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
print(f"Average Clustering Coefficient: {nx.average_clustering(G, weight='weight'):.4f}")
print(f"Is Strongly/Weakly Connected: {nx.is_connected(G)}")