import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# 1. Molecular Validation (D1: Antidesma alkaloid analog)
smiles_str = "CN1CCC23C4CC5=C1C3C(O)CC45"
mol = Chem.MolFromSmiles(smiles_str)
if mol is None:
    mol = Chem.MolFromSmiles("CN1CCC23C4CC5=C1C3CC45")

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Network Analysis of Molecular Graph
g = nx.Graph()
for atom in mol.GetAtoms():
    g.add_node(atom.GetIdx(), symbol=atom.GetSymbol())
for bond in mol.GetBonds():
    g.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), order=bond.GetBondTypeAsDouble())

deg_centrality = nx.degree_centrality(g)
avg_deg = np.mean(list(deg_centrality.values()))

# 3. Dynamical System (Neuro-pharmacological ODE)
def neuro_ode(t, y):
    V, n = y
    dVdt = (0.04 * V**2 + 5 * V + 140 - n + 5.0 * np.sin(t)) / 10.0
    dndt = 0.02 * (0.2 * (V + 75) - n)
    return [dVdt, dndt]

sol = solve_ivp(neuro_ode, [0, 50], [-65.0, 5.0], t_eval=np.linspace(0, 50, 10))

# 4. Brian2 Neural Simulation
start_scope()
G = NeuronGroup(10, 'dv/dt = ((-65 - v) + 10*sin(t)) / (10*ms) : volt', method='exact')
G.v = -65 * mV
run(5 * ms)

# 5. Output Results Table
print("Property | Value")
print("-" * 30)
print(f"Molecular Weight | {mw:.2f}")
print(f"LogP | {logp:.2f}")
print(f"Network Nodes | {g.number_of_nodes()}")
print(f"Average Degree Centrality | {avg_deg:.4f}")
print(f"ODE Final Voltage | {sol.y[0][-1]:.2f}")