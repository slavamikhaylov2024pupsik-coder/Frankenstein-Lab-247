import numpy as np
import networkx as nx
from scipy.stats import norm

def simulate_stability():
    time_steps = 100
    decay_rate = 0.042
    
    print(f"{'Time_ms':<10} | {'Decay':<10} | {'Energy_J':<10} | {'State':<10} | {'Eff_%':<10} | {'Spike_Hz':<10}")
    print("-" * 75)
    
    results = []
    for t in range(0, time_steps, 20):
        energy_gen = -np.log(decay_rate * (1 + t/100))
        efficiency = 94.2 * (np.exp(-decay_rate * t/10))
        
        row = {
            "Time_ms": t * 10,
            "Decay_Factor": round(decay_rate * (1 + t/50), 4),
            "Energy_J": round(energy_gen, 4),
            "Lattice_State": "Rigid" if t % 2 == 0 else "Fluid",
            "Efficiency_Percent": round(efficiency, 2),
            "Spike_Rate_Hz": round(15.5 + np.random.normal(0, 0.5), 2)
        }
        results.append(row)
        
        print(f"{row['Time_ms']:<10} | {row['Decay_Factor']:<10} | {row['Energy_J']:<10} | "
              f"{row['Lattice_State']:<10} | {row['Efficiency_Percent']:<10} | {row['Spike_Rate_Hz']:<10}")
    
    return results

# Graph-based connectivity simulation
def simulate_network():
    G = nx.erdos_renyi_graph(10, 0.5)
    centrality = nx.degree_centrality(G)
    return centrality

simulate_stability()
simulate_network()