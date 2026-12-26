import numpy as np
import networkx as nx

def run_simulation():
    G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
    adj_matrix = nx.to_numpy_array(G)
    
    steps = 10
    results = []
    
    for step in range(steps):
        state = np.random.rand(20)
        interaction = np.dot(adj_matrix, state)
        mean_val