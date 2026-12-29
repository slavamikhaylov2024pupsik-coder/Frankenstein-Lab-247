import numpy as np
import scipy.stats as stats
import sympy as sp
import networkx as nx

data = np.random.normal(0, 1, 100)
mean = np.mean(data)
std_dev = np.std(data)

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(x)
derivative = sp.diff(expr, x)

G = nx.erdos_renyi_graph(10, 0.5)
degree_centrality = nx.degree_centrality(G)

results = [
    ("Metric", "Value", "Notes"),
    ("Mean", f"{mean:.4f}", "Dataset mean"),
    ("Std Dev", f"{std_dev:.4f}", "Dataset std"),
    ("Derivative", str(derivative)[:15], "SymPy diff"),
    ("Graph Nodes", str(len(G.nodes)), "NetworkX")
]

for row in results:
    print(f"{row[0]:<15} | {row[1]:<15} | {row[2]:<15}")