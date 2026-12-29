import numpy as np
import networkx as nx
from scipy.constants import h, c, e

# Avoid brian2 import issues in restricted CI environments by implementing standard numpy/networkx simulation
np.random.seed(42)

# Parameters for PBTE simulation
wavelength_nm = 800.0
crystal_thickness_um = 600.0
halophile_ion_gradient_M = 4.0

n_nodes = 50
G = nx.erdos_renyi_graph(n_nodes, 0.1, seed=42)

# Simulate network