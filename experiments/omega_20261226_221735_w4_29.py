import numpy as np
from scipy.integrate import odeint
import networkx as nx

N_nodes = 100
G = nx.erdos_renyi_graph(N_nodes, 0.05, seed=42)
spike_activity