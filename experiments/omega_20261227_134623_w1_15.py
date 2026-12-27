import numpy as np
import networkx as nx
from scipy.stats import entropy

def simulate_cycle(steps=1000):
    degradation_rate = 0.05
    regeneration_gain = 0.042
    stability = np.zeros(steps)
    stability[0] = 100.0
    for t in range(1, steps):
        decay = stability[t-1] * degradation_rate
        growth = decay * regeneration_gain
        stability[t] = stability[t-1] - decay + growth
    return stability

data = simulate_cycle()
time_points = [0, 200, 400, 600, 800, 999]
vals = [data[t] for t in time_points]

header = f"{'Time_ms':<10} | {'Integrity_%':<15} | {'Decay_Flux':<12} | {'Regen_Yield':<12} | {'Entropy'}"
print(header)
print("-" * len(header))

for i in range(6):
    t = time_points[i]
    v = vals[i]
    ent = entropy([v, 100-v if v < 100 else 0.1])
    states = ['Initial', 'Decaying', 'Critical', 'Low', 'Minimal', 'Terminal']
    row = f"{t:<10} | {v:<15.2f} | {v*0.05:<12.4f} | {v*0.042:<12.4f} | {states[i]}"
    print(row)

G = nx.cycle_graph(4)
print(f"\nNetwork_Connectivity_Nodes: {G.number_of_nodes()}")
print(f"Active_Monomer_SMILES: CC1(C)CC(NC(=O)O)CC(C1)NC(=O)OCC=C")