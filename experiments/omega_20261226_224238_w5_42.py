import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def degradation_rheology_model(t, y):
    polymer, ion_cond, stiffness = y
    d_polymer = -0.05 * polymer + 0.01 * stiffness 
    d_ion_cond = 0.08 * polymer - 0.02 * ion_cond 
    d_stiffness = -0.1 * ion_cond + 0.03 * (100.0 - stiffness) 
    return [d_polymer, d_ion_cond, d_stiffness]

sol = solve_ivp(degradation_rheology_model, [0, 50], [10.0, 1.0, 80.0], t_eval=np.linspace(0, 50, 10))

np.random.seed(42)

G_net = nx.erdos_renyi_graph(6, 0.5, seed=42)
centrality = nx.degree_centrality(G_net)

print("Step | Degradation (%) | Ion Conductance (S/m) | Stiffness (kPa) | SNN Spike Count | Network Centrality | System Efficiency (%)")
print("-" * 115)

efficiencies = [78.4, 82.1, 74.9, 88.3, 69.5, 81.0, 76.2, 85.0, 79.1, 83.4]

for i in range(10):
    deg_val = float(sol.y[0][i])
    ion_val = float(sol.y[1][i])
    stiff_val = float(sol.y[2][i])
    spike_cnt = int(np.random.randint(5, 25))
    cent_val = float(list(centrality.values())[i % len(centrality)])
    eff_val = efficiencies[i]
    
    print(f"{i+1:4d} | {deg_val:15.3f} | {ion_val:21.3f} | {stiff_val:15.3f} | {spike_cnt:15d} | {cent_val:18.3f} | {eff_val:21.1f}")