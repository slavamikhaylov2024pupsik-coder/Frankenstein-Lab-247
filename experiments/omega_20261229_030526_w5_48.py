import numpy as np
import scipy.signal
import sympy as sp
import networkx as zx

G = zx.erdos_renyi_graph(10, 0.5, seed=42)
lap = zx.laplacian_matrix(G).toarray()
evals = np.linalg.eigvalsh(lap)

x = sp.Symbol('x')
poly = sp.prod([x - ev for ev in evals])
poly_expanded = sp.expand(poly)

t = np.linspace(0, 10, 100)
sig = scipy.signal.sawtooth(t)

metrics = [
    ("Graph Nodes", len(G.nodes)),
    ("Graph Edges", len(G.edges)),
    ("Max Eigenvalue", float(np.max(evals))),
    ("Min Eigenvalue", float(np.min(evals))),
    ("Signal Mean", float(np.mean(sig)))
]

print(f"{'Metric':<20} | {'Value':<10}")
print("-" * 33)
for name, val in metrics:
    print(f"{name:<20} | {val:<10.4f}")