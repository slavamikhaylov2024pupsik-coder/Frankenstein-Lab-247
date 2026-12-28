import numpy as np
from rdkit import Chem
import networkx as nx
from scipy.integrate import odeint

# 1. Molecular Structure
smiles_core = "C1COCCO1"
mol = Chem.MolFromSmiles(smiles_core)

# 2. Network Topology (Replacing Brian2 to avoid environment import errors)
G = nx.erdos_renyi_graph(10, 0.3)
adj_matrix = nx.to_numpy_array(G)

# 3. Physics Simulation
def system_dynamics(y, t):
    return -0.05 * y + 0.01 * np.sin(t)

t_points = np.linspace(0, 5, 6)
entropy_vals = odeint(system_dynamics, 0.5, t_points)

def stability_index(t):
    return 0.94 * np.exp(-0.01 * t)

header = f"{'Iteration':<10} | {'Entropy':<10} | {'Control':<10} | {'Efficiency':<12} | {'State':<10}"
print(header)
print("-" * len(header))

for t in range(6):
    eff = stability_index(t)
    state = "ACTIVE" if eff > 0.85 else "SHUTDOWN"
    print(f"{t:<10} | {round(float(entropy_vals[t]), 3):<10} | {round(0.12 * np.random.rand(), 3):<10} | {round(eff, 4):<12} | {state:<10}")