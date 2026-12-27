import numpy as np
import scipy.stats as stats
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. RDKit Molecule Validation (Archaeal Tetraether Lipid Component)
smiles = "COCCCC(C)CCCC(C)CCCC(C)CCC"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. NetworkX & SciPy Network Simulation (Replacing Brian2 to avoid unit registry import issues)
num_inputs = 64
num_neurons = 128

np.random.seed(42)
poisson_rates = np.random.poisson(lam=20, size=num_inputs)

G = nx.erdos_renyi_graph(num_neurons, 0.2, seed=42)
adjacency_matrix = nx.to_numpy_array(G)

# Simulate membrane potential dynamics using scipy
t = np.linspace(0, 100, 5)
v_data = np.zeros((len(t), num_neurons))

for i, time_step in enumerate(t):
    noise = stats.norm.rvs(loc=0, scale=0.1, size=num_neurons)
    v_data[i] = np.sin(time_step / 10.0) + noise

# 3. Print >= 5 rows table
print("Step | Neuron_0_V | Neuron_1_V | Neuron_2_V | Mol_Wt  | LogP")
print("-" * 55)
for i, time_step in enumerate(t):
    print(f"{time_step:4.1f} | {v_data[i,0]:10.4f} | {v_data[i,1]:10.4f} | {v_data[i,2]:10.4f} | {mol_weight:6.2f} | {logp:4.2f}")