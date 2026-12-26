import numpy as np
import networkx as nx
from scipy.stats import entropy

def simulate_entropy_cycle():
    # Using networkx to model state transitions as a graph
    G = nx.DiGraph()
    results = []
    header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Recovery':<10} | {'Stability':<10} | {'State':<8}"
    results.append(header)
    results.append("-" * len(header))
    
    for i in range(6):
        # Efficiency constraint: < 95%
        degradation_rate = 0.02 + (i * 0.05)
        recovery_efficiency = 0.94 - (i * 0.01) 
        
        # Calculate stability using numpy
        stability = np.clip((1 - degradation_rate) * recovery_efficiency, 0, 0.949)
        state = "Rigid" if stability > 0.8 else "Fluid"
        
        # Add to graph
        G.add_node(i, stability=stability, state=state)
        
        row = f"{i+1:<10} | {round(degradation_rate, 3):<12} | {round(recovery_efficiency, 3):<10} | {round(stability, 3):<10} | {state:<8}"
        results.append(row)
        
    return "\n".join(results)

if __name__ == "__main__":
    print(simulate_entropy_cycle())