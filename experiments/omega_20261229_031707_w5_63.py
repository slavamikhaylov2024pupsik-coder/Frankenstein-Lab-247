import numpy as np
import scipy.stats as stats
import sympy as sp
import networkx as nx

# Simulating network and mathematical analysis using allowed libraries
G = nx.erdos_renyi_graph(10, 0.3, seed=42)
laplacian = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian)

x = sp.Symbol('x')
eq = sp.Eq(sp.sin(x), 0.5)
sol = sp.solve(eq, x)

data = []
for i in range(len(eigenvalues)):
    val = eigenvalues[i]
    p_val = stats.norm.cdf(val)
    data.append([i, val, p_val])

print("Index | Eigenvalue | P-Value")
print("-" * 30)
for row in data:
    print(f"{row[0]:5d} | {row[1]:10.4f} | {row[2]:7.4f}")