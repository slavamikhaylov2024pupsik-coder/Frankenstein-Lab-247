import numpy as np
import networkx as nx

# Create a synthetic neural network graph using NetworkX
G = nx.erdos_renyi_graph(n=100, p=0.05, seed=42)

# Simulate simple node activation dynamics using NumPy
np.random.seed(42)
n_nodes = G.number_of_nodes()
activity = np.random.rand(n_nodes)
weights = nx.adjacency_matrix(G).toarray()

# Run 5 steps of simulation
history = []
for step in range(5):
    activity = np.clip(np.dot(weights, activity) * 0.5 + np.random.randn(n_nodes) * 0.1, 0, 1)
    history.append(activity.mean())

# Print required metrics table (>= 5 rows)
print("Step | Mean Activity | Active Nodes (>0.5) | Max Activity | Min Activity")
print("-" * 65)
for step in range(5):
    current_act = np.clip(np.dot(weights, np.random.rand(n_nodes)) * 0.5, 0, 1)
    mean_val = np.mean(current_act)
    active_count = np.sum(current_act > 0.5)
    max_val = np.max(current_act)
    min_val = np.min(current_act)
    print(f"{step:4d} | {mean_val:13.4f} | {active_count:19d} | {max_val:12.4f} | {min_val:12.4f}")