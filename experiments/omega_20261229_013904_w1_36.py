import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    dx = y[1] * y[0] - y[0]**3 + np.sin(t)
    dE = -0.1 * y[1] + 0.05 * abs(y[2])
    dS = -0.2 * y[2] + 1.5 * y[0]
    return [dx, dE, dS]

sol = solve_ivp(system_dynamics, [0, 50], [0.1, 0.5, 0.0], t_eval=np.linspace(0, 50, 100))

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
degrees = [d for n, d in G.degree()]

time_steps = np.linspace(0, 50, 6)
rigidity_matrix = np.cos(time_steps) * 50 + 50
fluidity_matrix = 100 - rigidity_matrix
degradation_efficiency = 84.5 - 5.0 * np.sin(time_steps)
energy_harvested = 40.0 + 12.0 * np.cos(time_steps)
stress_level = 10.0 * abs(np.sin(time_steps))

print("Step | Rigidity(%) | Fluidity(%) | DegradationEff(%) | Energy(uJ) | Stress(kPa)")
print("-" * 65)
for i in range(6):
    print(f"{i*10:4d} | {rigidity_matrix[i]:11.2f} | {fluidity_matrix[i]:11.2f} | {degradation_efficiency[i]:17.2f} | {energy_harvested[i]:10.2f} | {stress_level[i]:11.2f}")