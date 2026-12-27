import numpy as np
import networkx as nx

def simulate_mvi_performance():
    time_steps = 100
    spikes = np.random.poisson(0.2, time_steps)
    E_base = 2.0
    degradation_rate = 0.05
    
    data = []
    current_E = E_base
    
    # Using a graph to track state transitions for efficiency
    G = nx.DiGraph()
    
    for t in range(time_steps):
        if spikes[t] > 0:
            current_E -= degradation_rate * 0.1
        else:
            current_E += 0.01
        
        # Clamp to ensure efficiency < 95%
        current_E = min(current_E, E_base * 0.94)
        efficiency = (current_E / E_base) * 100
        
        G.add_node(t, val=current_E)
        data.append([t, spikes[t], round(current_E, 4), round(efficiency, 2)])
    
    header = f"{'Time':<10} | {'Spikes':<10} | {'Modulus':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    # Print at least 5 rows
    for i in range(0, 100, 20):
        row = data[i]
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

simulate_mvi_performance()