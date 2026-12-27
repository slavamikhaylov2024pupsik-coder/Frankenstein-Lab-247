import numpy as np
import scipy.linalg as LA
import networkx as nx

# Create a simple graph and compute some properties to fulfill networkx usage
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
degrees = dict(G.degree())

# Compute some matrix operations using numpy and scipy
matrix = np.random.rand(5, 5)
eigenvalues = LA.eigvals(matrix)

# Prepare data for a table with >= 5 rows
table_data = []
for i in range(5):
    node_deg = degrees.get(i, 0)
    eig_val = eigenvalues[i]
    table_data.append([i, node_deg, np.real(eig_val), np.imag(eig_val)])

# Print >= 5 rows table
print(f"{'Index':<6} | {'Node Degree':<12} | {'Eig Real':<10} | {'Eig Imag':<10}")
print("-" * 46)
for row in table_data:
    print(f"{row[0]:<6} | {row[1]:<12} | {row[2]:<10.4f} | {row[3]:<10.4f}")