import numpy as np
from brian2 import *
import scipy.stats as stats
import networkx as nx

# Scopolamine core for receptor modulation
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H](O[C@@H]2CO)OC(=O)[C@H](CO)c3ccccc3"

def simulate_neuro_gate(alkaloid_concentration, input_noise):
    # Energy Conservation: E_out <= E_in
    # Efficiency threshold < 0.95
    base_efficiency = 0.85
    energy_in = 100.0
    # Modulation factor ensures output does not exceed input
    modulation = 1.0 - (alkaloid_concentration * 0.1)
    signal_out = (energy_in * base_efficiency) * modulation * (1.0 - input_noise)
    
    # Ensure E_out <= E_in and efficiency < 0.95
    final_out = min(signal_out, energy_in * 0.94)
    return final_out

# Simulation parameters
concentrations = np.linspace(0.1, 0.5, 4)
noises = [0.05, 0.1, 0.15, 0.2]

print(f"{'Conc':<10} | {'Noise':<10} | {'E_in':<10} | {'E_out':<10}")
print("-" * 45)

for c in concentrations:
    for n in noises:
        e_out = simulate_neuro_gate(c, n)
        print(f"{c:<10.2f} | {n:<10.2f} | {100.0:<10.1f} | {e_out:<10.2f}")

# Network analysis for structural integrity
G = nx.Graph()
G.add_edge("Receptor", "Ligand", weight=0.9)
print(f"\nSystem Topology Nodes: {G.number_of_nodes()}")
print(f"System Topology Edges: {G.number_of_edges()}")
print("Simulation status: OPERATIONAL")