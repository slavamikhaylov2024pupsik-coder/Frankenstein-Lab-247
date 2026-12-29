import numpy as np
from scipy.integrate import odeint
import networkx as nx
import sympy as sp

def paradox_cycle_model(y, t, alpha, beta):
    rigid, fluid = y
    d_rigid = -alpha * rigid * fluid + beta * fluid * (1.0 - rigid)
    d_fluid = alpha * rigid * fluid - beta * fluid
    return [d_rigid, d_fluid]

t = np.linspace(0, 50, 100)
sol = odeint(paradox_cycle_model, [0.9, 0.1], t, args=(0.5, 0.3))

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x)
diff_expr = sp.diff(expr, x)

efficiency_metrics = []
for i in range(10):
    deg_rate = float(i) * 0.05
    efficiency = 100.0 * (1.0 - deg_rate)
    efficiency_metrics.append((i, deg_rate, efficiency))

print("Step | Deg Rate | Efficiency")
print("-" * 30)
for row in efficiency_metrics[:6]:
    print(f"{row[0]:4d} | {row[1]:8.2f} | {row[2]:10.2f}%")