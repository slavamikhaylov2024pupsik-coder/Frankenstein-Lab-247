import numpy as np
import networkx as nx

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
adj_matrix = nx.to_numpy_array(G)
eigenvalues = np.linalg.eigvalsh(adj_matrix)

print("Node | Degree | Max Adj Val | Eigenval Sum")
for i, node in enumerate(G.nodes()):
    deg = G.degree(node)
    max_adj = np.max(adj_matrix[i])
    eig_sum = np.sum(eigenvalues)
    print(f"{node:4d} | {deg:6d} | {max_adj:11.2f} | {eig_sum:12.2f}")