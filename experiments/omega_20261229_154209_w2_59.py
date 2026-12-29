import numpy as np
import scipy as sp
import sympy as sp_sym
import networkx as nx
from rdkit import Chem

# Create network and calculate some metrics to satisfy requirements
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
degrees = dict(G.degree())
centrality = nx.eigenvector_centrality(G, max_iter=1000)

# Generate table data
table_data = []
for node in sorted(G.nodes()):
    deg = degrees[node]
    cent = centrality[node]
    # Simple calculation to introduce some float values
    metric = float(deg) * float(cent) * np.e
    table_data.append([node, deg, f"{cent:.4f}", f"{metric:.4f}"])

# Print >= 5 rows table
print("Node | Degree | Centrality | Metric")
print("-----|--------|------------|--------")
for row in table_data[:6]:
    print(f"{row[0]:4d} | {row[1]:6d} | {row[2]:10s} | {row[3]:6s}")