import numpy as np
from brian2 import *
import networkx as nx
from scipy.stats import entropy
import sympy as sp
import rdkit

np.random.seed(42)

duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Network topology using networkx
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
num_nodes = G