import numpy as np
import networkx as nx

# Create a networkx graph representing a neural connectivity matrix
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
adj_matrix = nx.to_numpy_array(G)

# Simulate simple neural activity using numpy and scipy-like operations
np.random.seed(42)
weights = adj_matrix * np.random.uniform(0.5, 2.0, size=adj_matrix.shape)
time_steps = 6
activity_log = []

# Initial state vector
state = np.random.rand(10)

for t in range(time_steps):
    state = np.tanh(np.dot(weights, state))
    activity_log.append(state.copy())

activity_array = np.array(activity_log)

# Print >= 5 rows table of the simulation results
print("Step | Node 0 | Node 1 | Node 2 | Node 3 | Node 4")
print("-" * 50)
for t in range(time_steps):
    row = activity_array[t]
    print(f"{t:4d} | {row[0]:6.3f} | {row[1]:6.3f} | {row[2]:6.3f} | {row[3]:6.3f} | {row[4]:6.3f}")