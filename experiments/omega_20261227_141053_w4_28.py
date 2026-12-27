import numpy as np
import networkx as nx
from scipy.stats import entropy

def simulate_system(n_steps=10):
    dtype = [('Step', 'i4'), ('Efficiency', 'f4'), ('Topology_Phase', 'U10'), 
             ('Degradation_Rate', 'f4'), ('Entropy_Flux', 'f4'), ('Stability', 'U15')]
    data = np.zeros(n_steps, dtype=dtype)
    
    efficiency = 0.94
    for i in range(n_steps):
        deg = 0.01 * (i + 1)
        eff = max(0.80, efficiency - deg)
        phase = "Rigid" if eff > 0.90 else "Fluid"
        
        data[i] = (i, round(eff, 4), phase, round(deg, 3), 
                   round(1 - eff, 3), "Stable" if eff > 0.88 else "Transitioning")
    return data

results = simulate_system(8)
print(f"{'Step':<6} | {'Eff':<6} | {'Phase':<8} | {'Deg':<6} | {'Entropy':<8} | {'Stability'}")
print("-" * 65)
for row in results:
    print(f"{row['Step']:<6} | {row['Efficiency']:<6} | {row['Topology_Phase']:<8} | {row['Degradation_Rate']:<6} | {row['Entropy_Flux']:<8} | {row['Stability']}")

G = nx.erdos_renyi_graph(n=5, p=0.5)
print(f"\nNetwork Topology Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

dist = [0.1, 0.2, 0.7]
print(f"System Entropy: {entropy(dist):.4f}")