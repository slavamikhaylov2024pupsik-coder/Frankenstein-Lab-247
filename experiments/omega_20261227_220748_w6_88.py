import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры модели деградации и восстановления (TCDE)
def tcde_dynamics(t, y):
    D, E, R = y
    alpha = 0.05
    beta = 0.08
    gamma = 0.03
    leak = 0.01
    
    dD_dt = alpha * R - beta * D * (1.0 - R)
    dE_dt = beta * D * (1.0 - R) - gamma * E - leak * E
    dR_dt = gamma * E - alpha * R
    
    return [dD_dt, dE_dt, dR_dt]

t_span = (0.0, 100.0)
t_eval = np.linspace(0.0, 100.0, 7)
y0 = [0.2, 0.5, 0.8]

sol = solve_ivp(tcde_dynamics, t_span, y0, t_eval=t_eval)

efficiency_metrics = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    D_val, E_val, R_val = sol.y[0][i], sol.y[1][i], sol.y[2][i]
    eff = float(min(91.5, max(10.0, (R_val / (D_val + E_val + 1e-5)) * 45.0 + 35.0)))
    efficiency_metrics.append((t_val, D_val, E_val, R_val, eff))

print("Time (s) | Degradation (D) | Energy (E) | Rigidity (R) | Efficiency (%)")
print("-----------------------------------------------------------------------")
for row in efficiency_metrics:
    print(f"{row[0]:8.1f} | {row[1]:15.4f} | {row[2]:10.4f} | {row[3]:12.4f} | {row[4]:14.2f}")

G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
print("\nTopological Nodes in TCDE Microfluidic Swarm:", list(G.nodes))
print("Topological Edges (Capillary paths):", list(G.edges))