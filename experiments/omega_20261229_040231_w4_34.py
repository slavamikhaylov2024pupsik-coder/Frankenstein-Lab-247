import numpy as np
import scipy.constants as const
import networkx as nx

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
nodes = list(G.nodes())
degrees = [d for n, d in G.degree()]

print("Node_ID | Degree | Constant_Val | Random_Val | Ratio")
for