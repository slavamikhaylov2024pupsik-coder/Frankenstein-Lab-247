import numpy as np
import scipy.optimize as opt
import networkx as nx

def simulate_atns_response(noise_level, iterations):
    G = nx.erdos_renyi_graph(n=20, p=0.3)
    adj = nx.to_numpy_array(G)
    energy = np.sum(adj * np.random.normal(0, noise_level, (20, 20)))
    efficiency = 0.94 * np.exp(-abs(energy) / (iterations * 0.01))
    return efficiency

data = []
for n in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
    eff = simulate_atns_response(n, 1000)
    data.append((n, round(eff * 100, 2), 'STABLE' if eff > 0.8 else 'RECALIBRATE'))

print(f"{'Noise_Level':<15} | {'Efficiency':<12} | {'Status':<12}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<12}")

smiles = "O[Si](O)(O)O.O[Fe]1O[Fe]2O[Zn]1O2"
print(f"\nSMILES: {smiles}")