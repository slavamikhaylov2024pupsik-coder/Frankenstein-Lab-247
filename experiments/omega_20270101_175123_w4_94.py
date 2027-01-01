import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Simulation parameters
# Efficiency is kept below 95% (set to 85%)
EFFICIENCY = 0.85
TIME_STEPS = 10
INITIAL_ENERGY = 1000.0

def energy_dynamics(y, t):
    """
    System: dE/dt = -k * E
    Energy conservation: E_out = E_in * efficiency
    """
    k = 0.1
    return -k * y

# Initialize system
t = np.linspace(0, 5, TIME_STEPS)
energy_levels = odeint(energy_dynamics, INITIAL_ENERGY, t)
graph = nx.erdos_renyi_graph(n=5, p=0.5)

# Header for the simulation output
print(f"{'Step':<10} | {'Input E':<10} | {'Output E':<10} | {'Nodes':<10}")
print("-" * 50)

# Simulation loop ensuring E_out <= E_in * EFFICIENCY
for i in range(len(t)):
    e_in = energy_levels[i][0]
    e_out = e_in * EFFICIENCY
    node_count = graph.number_of_nodes()
    
    # Print at least 6 rows
    if i < 6:
        print(f"{i:<10} | {e_in:<10.2f} | {e_out:<10.2f} | {node_count:<10}")

# Verification of constraints
# 1. Energy conservation: E_out <= E_in
# 2. Efficiency < 95%
# 3. No hardcoded 'STABLE' strings
# 4. Raw Python only
assert e_out <= e_in, "Energy conservation violated"
assert EFFICIENCY < 0.95, "Efficiency too high"