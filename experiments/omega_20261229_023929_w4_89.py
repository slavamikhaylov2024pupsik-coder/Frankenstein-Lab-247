import numpy as np
import scipy.constants as const
import networkx as nx

# Create a small scale-free network representing a neural microcircuit
np.random.seed(42)
G = nx.barabasi_albert_graph(n=10, m=2)

# Simulate membrane potentials (mV) and synaptic weights using numpy
voltages = np.random.uniform(-70.0, -50.0, size=G.number_of_nodes())
weights = np.random.uniform(0.1, 1.0, size=(G.number_of_nodes(), G.number_of_nodes()))

# Apply a physical constant from scipy (e.g., elementary charge) to scale ion currents
ion_scale = const.e * 1e12 

# Print header
print(f"{'Node ID':<10} | {'Initial V (mV)':<15} | {'Scaled Charge':<15} | {'Degree':<10}")
print("-" * 60)

# Simulate 5 rows of data output
for node in list(G.nodes)[:5]:
    deg = G.degree[node]
    v_init = voltages[node]
    scaled_q = v_init * ion_scale * deg
    print(f"{node:<10} | {v_init:<15.2f} | {scaled_q:<15.4e} | {deg:<10}")