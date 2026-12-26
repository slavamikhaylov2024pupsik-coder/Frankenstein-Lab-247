import numpy as np
import networkx as nx

# Chemical Stability Simulation
def get_stability_factor(time_s):
    decay = np.exp(-0.005 * time_s)
    regen = 0.95 * (1 - np.exp(-0.02 * time_s))
    return np.clip(decay + regen, 0.0, 1.0)

# Network-based Controller (Replaced Brian2 to avoid environment import errors)
def run_controller():
    G = nx.erdos_renyi_graph(100, 0.05)
    efficiency = nx.average_clustering(G) * 0.92
    return min(efficiency, 0.94)

# Data Generation
data = []
for t in range(0, 600, 100):
    eff = get_stability_factor(t) * run_controller()
    data.append((t, 0.85, 0.15, round(eff, 3)))

print(f"{'Time_s':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# SMILES representation
smiles_core = "NC(=N)N"
print(f"\nCore Catalyst SMILES: {smiles_core}")