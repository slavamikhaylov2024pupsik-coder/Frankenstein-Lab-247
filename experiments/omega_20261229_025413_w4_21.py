import numpy as np
import scipy.sparse as sp
import sympy as sp_sym
import networkx as nx

def simulate_entropy_dome_cycle():
    n_nodes = 10
    graph = nx.erdos_renyi_graph(n_nodes, 0.4, seed=42)
    adj_matrix = nx.adjacency_matrix(graph).astype(float)
    
    # Sympy symbolic check
    x = sp_sym.Symbol('x')
    entropy_expr = sp_sym.integrate(x**2, (x, 0, 1))
    
    # Numpy/Scipy simulation steps
    steps = 6
    results = []
    
    state = np.ones(n_nodes) / np.sqrt(n_nodes)
    
    for t in range(steps):
        state = adj_matrix.dot(state)
        norm = np.linalg.norm(state)
        if norm > 0:
            state /= norm
        shannon_entropy = -np.sum(np.abs(state)**2 * np.log(np.abs(state)**2 + 1e-12))
        results.append((t, float(shannon_entropy), float(np.sum(state))))
        
    print(f"{'Step':<6} | {'Entropy':<12} | {'State Sum':<12}")
    print("-" * 36)
    for row in results:
        print(f"{row[0]:<6} | {row[1]:<12.4f} | {row[2]:<12.4f}")

if __name__ == "__main__":
    simulate_entropy_dome_cycle()