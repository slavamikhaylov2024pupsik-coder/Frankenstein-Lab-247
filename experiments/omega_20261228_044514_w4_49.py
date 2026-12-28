import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as ans_net

def simulate_system():
    # 1. NetworkX topology simulation for mechanical stress distribution
    G = ans_net.erdos_renyi_graph(10, 0.4, seed=42)
    centrality = ans_net.degree_centrality(G)
    activation_events = sum(centrality.values()) * 5

    # 2. Sympy symbolic check for C-F bond energy degradation
    E_cf = sp.Symbol('E_cf')
    expr = sp.exp(-E_cf / 100.0)
    activation_rate = float(expr.subs(E_cf, 485))

    # 3. Physics / ODE Simulation
    def material_dynamics(y, t):
        return -activation_rate * y[0] + activation_events

    t = np.linspace(0, 10, 5)
    y0 = [100.0]
    solution = odeint(material_dynamics, y0, t)

    print("Time | Concentration | Activation | CentralitySum")
    print("-" * 50)
    for i in range(len(t)):
        print(f"{t[i]:.1f} | {solution[i][0]:.4f}         | {activation_rate:.4f}     | {activation_events:.2f}")

simulate_system()