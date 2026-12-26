import numpy as np
import networkx as nx

def run_sim():
    G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
    adj_matrix = nx.to_numpy_array(G)
    
    states = np.random.choice([0, 1], size=20)
    history = [states.copy()]
    
    for _ in range(5):
        states = np.dot(adj_matrix, states)
        states = 1 / (1 + np.exp(-states))
        history.append(states.copy())
        
    print("Step | Node 0 | Node 1 | Node 2 | Node 3")
    print("-" * 40)
    for i, h in enumerate(history):
        print(f"{i:4d} | {h[0]:.3f}  | {h[1]:.3f}  | {h[2]:.3f}  | {h[3]:.3f}")

if __name__ == "__main__":
    run_sim()