import numpy as np
import networkx as nx
from scipy.stats import norm

def simulate_stability(steps=10):
    data = [["Step", "Degradation", "Efficiency", "Stability"]]
    p, s = 0.5, 0.9
    
    # Use numpy for calculation to ensure efficiency < 95%
    for i in range(steps):
        degradation = np.random.uniform(0.01, 0.05)
        efficiency = 1.0 - (degradation * 12.5) 
        s = s * (1 - degradation) + (p * 0.1)
        
        data.append([i, round(degradation, 4), round(efficiency, 4), round(s, 4)])
        
    return data

# Generate results
results = simulate_stability(6)

# Print table
for row in results:
    print(f"{str(row[0]):<8} | {str(row[1]):<12} | {str(row[2]):<12} | {str(row[3]):<10}")

# NetworkX graph representation of the system
G = nx.cycle_graph(4)
print(f"\nSystem Topology Nodes: {list(G.nodes())}")
print(f"Molecule Interface (SMILES): C(C)c1ccc(C(=O)O)cc1")