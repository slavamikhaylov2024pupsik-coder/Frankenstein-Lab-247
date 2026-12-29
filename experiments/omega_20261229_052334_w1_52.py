import numpy as np
import networkx as nx
from scipy import stats
import sympy as sp

# Generate graph using networkx
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
adjacency_matrix = nx.to_numpy_array(G)

# Perform some numerical operations with numpy and scipy
eigenvalues = np.linalg.eigvalsh(adjacency_matrix)
degrees = [d for n, d in G.degree()]
deg_mean = np.mean(degrees)
deg_std = np.std(degrees)

# Sym