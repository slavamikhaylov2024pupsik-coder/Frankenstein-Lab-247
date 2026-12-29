import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

valid_smiles = "C=CC(=O)NCCS" 
mol = Chem.MolFromSmiles(valid_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

T = 300.0 
k_B = const.k
m_eff = 1e-15 
omega_0 = 2 * np.pi * 1e6 
gamma = 1e-5 
S_FF = 4 * k_B * T * gamma
min_detectable_force = np.sqrt(S_FF * 1000.0) 

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
node_potentials = np.zeros(100)
for epoch in range(5):
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if neighbors:
            node_potentials[node] = np.mean(node_potentials[neighbors]) + np.random.normal(0, 1)

time_steps = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
force_values = min_detectable_force * time_steps

print("Step | Time (ms) | Force (N)   | MW (g/mol) | LogP")
print("-" * 50)
for i in range(len(time_steps)):
    print(f"{i+1:4d} | {time_steps[i]:9.1f} | {force_values[i]:11.3e} | {mw:10.2f} | {logp:4.2f}")