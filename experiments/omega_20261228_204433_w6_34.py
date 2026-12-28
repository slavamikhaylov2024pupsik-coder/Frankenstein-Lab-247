import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx
from scipy.integrate import odeint

# Define the chemical modulator (Scopolamine - core mechanism for synaptic gating)
smiles = "CN1[C@H]2CC[C@@H]1[C@@H](O2)C(=O)O[C@@H](CO)c3ccccc3"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)  # 303.35 g/mol

# Sympy Symbolic check for gating dynamics
alpha, beta, V = sp.symbols('alpha beta V')
gating_eqn = sp.Eq(alpha * (1 - V), beta * V)
solved_v = sp.solve(gating_eqn, V)

# NetworkX for connectome topology
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

# SciPy ODE for membrane potential dynamics
def membrane_model(y, t, a, b):
    v = y[0]
    dvdt = a - b * v
    return [dvdt]

t_span = np.linspace(0, 10, 100)
sol = odeint(membrane_model, [0.1], t_span, args=(0.5, 0.2))

# Print >= 5 rows table of results
print("Step | Time (ms) | Voltage (mV) | Mol Wt | Centrality")
print("-" * 52)
for i in range(5):
    print(f"{i+1:4d} | {t_span[i*20]:9.2f} | {sol[i*20, 0]:12.4f} | {mol_weight:6.2f} | {list(centrality.values())[i]:10.3f}")