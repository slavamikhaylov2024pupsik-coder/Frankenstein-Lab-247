import numpy as np
import networkx as nx

def run_simulation():
    np.random.seed(42)
    nodes = 10
    G = nx.erdos_renyi_graph(nodes, 0.4, seed=42)
    
    # Initialize states: [integrity, energy]
    states = np.random.rand(nodes, 2)
    
    history = []
    for step in range(5):
        # Degradation and regeneration dynamics
        degradation = np.random.rand(nodes, 2) * 0.1
        regeneration = np.random.rand(nodes, 2) * 0.12
        states = np.clip(states - degradation + regeneration, 0.0, 1.0)
        
        mean_integrity = np.mean(states[:, 0])
        mean_energy = np.mean(states[:, 1])
        history.append((step + 1, mean_integrity, mean_energy, nx.number_of_edges(G)))
        
    print(f"{'Step':<6} | {'Integrity':<10} | {'Energy':<10} | {'Edges':<6}")
    print("-" * 42)
    for row in history:
        print(f"{row[0]:<6} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<6}")

run_simulation()