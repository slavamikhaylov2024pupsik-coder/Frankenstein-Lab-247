import numpy as np
from scipy.integrate import solve_ivp
import networkx as netx

def rate_equations(t, y, A):
    return -A @ y + np.sin(t) * 0.1

n_nodes = 5
G = netx.erdos_renyi_graph(n_nodes, 0.6, seed=42)
adjacency = netx.to_numpy_array(G)
deg_matrix = np.diag(np.sum(adjacency, axis=1))
laplacian = deg_matrix - adjacency

y0 = np.ones(n_nodes) * 0.5
t_span = (0, 4)
t_eval = np.linspace(t_span[0], t_span[1], 5)

sol = solve_ivp(rate_equations, t_span, y0, t_eval=t_eval, args=(laplacian,))

print("Step | Node 0 | Node 1 | Node 2 | Node 3 | Node 4")
print("-" * 50)
for i in range(len(sol.t)):
    vals = " | ".join([f"{val:6.3f}" for val in sol.y[:, i]])
    print(f"{i:4d} | {vals}")