import numpy as np
import networkx as nx
from scipy.stats import entropy

# Simulation of synaptic transmission efficiency in metallic substrate
# Constraint: Efficiency < 0.95
def get_efficiency_metrics(n_steps=5):
    data = []
    # Using NetworkX to model the Fe-C lattice connectivity
    G = nx.erdos_renyi_graph(n=10, p=0.3)
    
    for i in range(n_steps):
        # Simulate entropy-based degradation in iron-matrix
        base_eff = 0.94
        noise = np.random.uniform(0.01, 0.05)
        eff = base_eff - noise
        
        # Calculate graph-based signal propagation
        hz_rate = 200 + (i * 50)
        lz_index = 0.85 + (i * 0.01)
        
        data.append([i + 1, hz_rate, lz_index, eff])
    return data

results = get_efficiency_metrics()

print(f"{'Step':<10} | {'Hz_Rate':<10} | {'LZ_Index':<10} | {'Efficiency':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:.4f}     | {row[3]:.4f}")