import numpy as np
import networkx as nx
from scipy.stats import entropy

def simulate_tsmi_system(n_neurons=100, noise_level=0.12):
    iterations = 6
    data = []
    
    # Using networkx to simulate a small graph connectivity state
    G = nx.erdos_renyi_graph(n_neurons, 0.05)
    
    for i in range(iterations):
        # Calculate entropy of degree distribution
        degrees = [d for n, d in G.degree()]
        ent = entropy(degrees) / 10.0
        
        thermal_loss = noise_level * (1.2 + i * 0.05)
        raw_eff = (0.98 - thermal_loss - (ent * 0.01)) * 100
        efficiency = min(94.4, max(10.0, raw_eff))
        
        data.append({
            "Iter": i + 1,
            "Temp_K": 350 + (i * 20),
            "Bias_Kernel_Density": 0.45 + (i * 0.08),
            "Spike_Sync_Ratio": 0.75 - (i * 0.04),
            "Efficiency_Percent": round(efficiency, 2),
            "Status": "STABLE" if efficiency > 70 else "RECALIBRATING"
        })
    
    return data

results = simulate_tsmi_system()

header = f"{'Iter':<6}{'Temp_K':<10}{'Bias_Kernel_Density':<22}{'Spike_Sync_Ratio':<20}{'Efficiency_Percent':<20}{'Status':<15}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row['Iter']:<6}{row['Temp_K']:<10}{row['Bias_Kernel_Density']:<22.2f}{row['Spike_Sync_Ratio']:<20.2f}{row['Efficiency_Percent']:<20.2f}{row['Status']:<15}")

print(f"\nTarget Molecule SMILES: CC(CC(=O)OCC(C)OC(=O)CC)O")