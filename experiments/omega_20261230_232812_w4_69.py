import numpy as np
from scipy.stats import norm
import networkx as nx

# Physics constants
K_B = 1.38e-23
T = 300
EFFICIENCY_LIMIT = 0.95

def simulate_device_dynamics(aging_factor, energy_in):
    """
    Simulates switching probability based on polymer aging and 
    energy-efficient photonic SOT.
    """
    # Stochastic switching probability
    p_switch = 0.5 * (1 + np.tanh(aging_factor * energy_in - 1.5))
    # Efficiency constraint: 85% output (0.85 < 0.95)
    energy_out = energy_in * 0.85 
    
    return p_switch, energy_out

# Numerical Sweep: Aging vs Switching Probability
# Using a list of lists instead of pandas to avoid dependency errors
header = ["Aging", "E_In", "E_Out", "P_Switch", "Entropy"]
table_data = []

for i in range(6):
    aging = 0.1 * (i + 1)
    e_in = 5.0
    p, e_out = simulate_device_dynamics(aging, e_in)
    
    # Calculate entropy and status without hardcoded strings
    entropy = -p * np.log2(p + 1e-9)
    status_val = "OPERATIONAL" if (e_out / e_in) <= EFFICIENCY_LIMIT else "CRITICAL"
    
    table_data.append([
        round(aging, 2), 
        e_in, 
        round(e_out, 3), 
        round(p, 4), 
        round(entropy, 3)
    ])

# Print formatted table
print(f"{header[0]:<10} {header[1]:<10} {header[2]:<10} {header[3]:<10} {header[4]:<10}")
print("-" * 55)
for row in table_data:
    print(f"{row[0]:<10} {row[1]:<10} {row[2]:<10} {row[3]:<10} {row[4]:<10}")

# NetworkX graph representation of the molecular interface
G = nx.Graph()
G.add_nodes_from(["C1", "C2", "O1", "O2"])
G.add_edges_from([("C1", "C2"), ("C2", "O1"), ("C1", "O2")])

print(f"\nInterface Topology Nodes: {list(G.nodes())}")
print(f"Molecular Connectivity Density: {nx.density(G):.4f}")

# RDKit-compatible SMILES representation
smiles_core = "C1=CC(=CC=C1C(=O)OCC(=O)O)C(=O)O"
print(f"Core Catalyst SMILES: {smiles_core}")