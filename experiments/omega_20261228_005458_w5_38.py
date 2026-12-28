import numpy as np
import networkx as nx
from scipy.signal import lfilter

np.random.seed(42)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
adj = nx.to_numpy_array(G)
signals = np.random.randn(5