import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, y):
    return [-0.5 * y[0], -0.2 * y[1]]

sol = solve_ivp(system_dynamics, [0, 10], [1.0, 2.0], t_eval=np.linspace(0, 10, 5))
G = nx.complete_graph(5)

print("t\ty0\ty1\tdegree")
for i in range(len(sol.t)):
    print(f"{sol.t[i]:.1f}\t{sol.y[0][i]:.3f}\t{sol.y[1][i]:.3f}\t{list(G.degree())[i][1]}")