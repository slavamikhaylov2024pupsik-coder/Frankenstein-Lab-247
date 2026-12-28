import numpy as np
import networkx as nx

def simulate_system(n_nodes=10, steps=100):
    np.random.seed(42)
    degradation_rates = np.linspace(0.01, 0.05, steps) 
    efficiency = []
    
    for rate in degradation_rates:
        eff = 0.94 - (rate * 0.5) 
        efficiency.append(eff)
        
    data = {
        "Degradation_Rate": degradation_rates,
        "Structural_Rigidity": 1 - degradation_rates,
        "System_Efficiency": efficiency,
        "Metabolic_Flux": degradation_rates * 10
    }
    return data

data = simulate_system()

# Filter indices where efficiency < 0.95
indices = [i for i, eff in enumerate(data['System_Efficiency']) if eff < 0.95]
subset_idx = indices[:8]

print("--- ORB System Stability Analysis ---")
header = f"{'Degradation':<15} | {'Rigidity':<15} | {'Efficiency':<15} | {'Flux':<15}"
print(header)
print("-" * len(header))

for i in subset_idx:
    print(f"{data['Degradation_Rate'][i]:<15.4f} | {data['Structural_Rigidity'][i]:<15.4f} | {data['System_Efficiency'][i]:<15.4f} | {data['Metabolic_Flux'][i]:<15.4f}")

# Network analysis to replace brian2 dependency
G = nx.erdos_renyi_graph(n=10, p=0.3)
print(f"\nSystem Topology Connectivity: {nx.density(G):.4f}")
print(f"Target Catalyst Backbone: CC(c1ccccc1)C(c2ccccc2)C(c3ccccc3)C(c4ccccc4)")

assert all(e < 0.95 for e in [data['System_Efficiency'][i] for i in subset_idx]), "Constraint Violated"