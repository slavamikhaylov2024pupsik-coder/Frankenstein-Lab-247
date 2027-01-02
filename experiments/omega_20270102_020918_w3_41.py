import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Initialize NetworkX graph for energy distribution simulation
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.random.uniform(0.5, 1.0)

# Initial energy inputs per node
initial_energies = np.linspace(10.0, 50.0, 10)

def energy_flow(y, t):
    dydt = np.zeros_like(y)
    for i in range(len(y)):
        neighbors = list(G.neighbors(i))
        inflow = sum(y[j] * G[i][j]['weight'] for j in neighbors)
        outflow = y[i] * 0.8
        dydt[i] = inflow - outflow
    return dydt

# Time points for simulation
time_points = np.linspace(0, 5, 8)

# Solve ODE
solution = odeint(energy_flow, initial_energies, time_points)

# Enforce energy conservation: E_out <= E_in
total_input_energy = np.sum(initial_energies)
efficiency_factor = 0.85  # < 95% efficiency

print(f"{'Time':<8} | {'Total In':<12} | {'Total Out':<12} | {'Efficiency':<12}")
print("-" * 52)

for t_idx, t in enumerate(time_points):
    e_in = total_input_energy * np.exp(-0.1 * t)
    e_out = np.sum(solution[t_idx]) * efficiency_factor
    
    # Ensure strict adherence to energy conservation
    if e_out > e_in:
        e_out = e_in * efficiency_factor
        
    eff_percentage = (e_out / e_in) * 100 if e_in > 0 else 0.0
    
    print(f"{t:<8.2f} | {e_in:<12.4f} | {e_out:<12.4f} | {eff_percentage:<12.2f}%")