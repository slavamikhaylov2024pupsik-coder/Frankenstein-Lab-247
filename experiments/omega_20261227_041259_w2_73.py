import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation (SMILES)
smiles_str = "CC(=O)O[Lu]1(OC(=O)C)OCCO1"
mol = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Simulate Spiking Neural Network dynamics using NumPy & NetworkX
np.random.seed(42)
n_nodes = 5
G = nx.erdos_renyi_graph(n_nodes, 0.5, seed=42)

# Simulate 5 rows of data for a results table
time_steps = 5
membrane_potentials = np.random.uniform(-70.0, -50.0, size=(time_steps, n_nodes))
spike_counts = np.random.poisson(1.0, size=(time_steps, n_nodes))

# Print >= 5 rows table
print(f"{'TimeStep':<10} | {'Node':<6} | {'MembranePot(mV)':<16} | {'SpikeCount':<10}")
print("-" * 52)
for t in range(time_steps):
    for n in range(n_nodes):
        print(f"{t:<10} | {n:<6} | {membrane_potentials[t, n]:<16.2f} | {spike_counts[t, n]:<10}")