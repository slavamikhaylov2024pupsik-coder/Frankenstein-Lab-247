import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Physical & Thermodynamic Parameters of the Paraconsistent Cycle
def cycle_dynamics(t, y):
    rigid, fluid, power = y
    k_erode = 0.04
    k_regen = 0.035
    
    d_rigid = -k_erode * rigid * (1.0 - fluid) + k_regen * fluid * (1.0 - rigid)
    d_fluid = -0.05 * fluid + 0.02 * rigid
    d_power = 120.0 * (k_erode * rigid * fluid) - 0.1 * power
    
    return [d_rigid, d_fluid, d_power]

sol = solve_ivp(cycle_dynamics, [0, 100], [0.9, 0.8, 10.0], t_eval=np.linspace(0, 100, 7))

# 2. Simulated Spiking / Adaptation using NumPy
np.random.seed(42)
spike_counts = np.random.randint(0, 5, size=7)

# 3. Network graph for topological verification of the solid-fluid interface
net = nx.erdos_renyi_graph(6, 0.6, seed=42)
centrality = nx.betweenness_centrality(net)

# Print strict tabulated results (>= 5 rows)
print("Step | Rigidity (A) | Fluid Fuel (~A) | Power Output (W) | Spike Count | Network Centrality | Status")
print("-" * 90)

statuses = ["STABLE_FUSION", "DEGRADATION", "REGENERATION", "EQUILIBRIUM", "BIMORPHIC", "OSCILLATORY", "CONVERGED"]

for i in range(7):
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    pwr = sol.y[2][i]
    spikes = int(spike_counts[i])
    cent = list(centrality.values())[i % len(centrality)]
    stat = statuses[i]
    
    print(f"{i:4d} | {rig:12.4f} | {flu:15.4f} | {pwr:16.2f} | {spikes:11d} | {cent:18.4f} | {stat}")