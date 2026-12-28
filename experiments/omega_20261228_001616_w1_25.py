import numpy as np
from scipy.integrate import odeint
import networkx as nx

time_steps = 100
t = np.linspace(0, 10, time_steps)

def elastic_modulus_dynamics(y, t):
    E, degradation = y
    dE_dt = -0.1 * E + 0.05 * (1.0 - degradation) * np.sin(t)
    dd_dt = 0.02 * E 
    return [dE_dt, dd_dt]

init_state = [100.0, 0.0]
sol = odeint(elastic_modulus_dynamics, init_state, t)
E_values = sol[:, 0]
deg_values = sol[:, 1]

efficiency_metric = 1.0 - (deg_values[:6] / 100.0)
efficiency_percentage = efficiency_metric * 90.0

print("Step | Time (s) | Modulus E (GPa) | Degradation | Eff. (%) | State A & ~A")
print("-" * 65)
for i in range(6):
    print(f"{i+1:4d} | {t[i]:8.2f} | {E_values[i]:15.4f} | {deg_values[i]:11.4f} | {efficiency_percentage[i]:8.2f} | Active")

G = nx.Graph()
G.add_edge("Rigid_Matrix", "Fluid_Gel", weight=E_values[-1])
G.add_edge("Fluid_Gel", "Degradation_Source", weight=deg_values[-1])
G.add_edge("Degradation_Source", "Rigid_Matrix", weight=np.mean(sol[:, 0]))
print("\nGraph Nodes:", list(G.nodes()))
print("Graph Edges density:", nx.density(G))