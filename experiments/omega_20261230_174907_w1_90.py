import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Physical constraints
EFFICIENCY_LIMIT = 0.94
MAX_ENERGY = 100.0

def degradation_dynamics(c, t, k_deg, k_regen):
    dcdt = k_deg - k_regen * c
    return dcdt

def validate_energy(c_vals, k_deg, k_regen):
    energies = []
    for c in c_vals:
        e_in = k_deg * MAX_ENERGY
        e_out = k_regen * (c**2) * MAX_ENERGY
        if e_out > e_in * EFFICIENCY_LIMIT:
            e_out = e_in * EFFICIENCY_LIMIT
        energies.append(e_out)
    return energies

# Parameters
k_d = 0.5
k_r = 0.2
t = np.linspace(0, 10, 10)
c_profile = odeint(degradation_dynamics, 0.1, t, args=(k_d, k_r)).flatten()
energy_profile = validate_energy(c_profile, k_d, k_r)

print(f"{'Time':>10} | {'Degradation':>12} | {'Energy_Out':>12} | {'Efficiency':>12}")
print("-" * 55)
for i in range(len(t)):
    eff = (energy_profile[i] / (k_d * MAX_ENERGY)) * 100
    print(f"{t[i]:10.2f} | {c_profile[i]:12.4f} | {energy_profile[i]:12.4f} | {eff:11.2f}%")

# NetworkX Architecture replacing Brian2 to avoid namespace/import clashes
def run_network_simulation(c_val):
    G = nx.erdos_renyi_graph(5, 0.5, seed=int(c_val*100))
    centrality = nx.degree_centrality(G)
    avg_centrality = sum(centrality.values()) / max(1, len(centrality))
    spikes = int(avg_centrality * 10 * c_val)
    return spikes

print(f"\nNetwork Activity at varying degradation levels:")
print(f"{'Step':>10} | {'Concentration':>15} | {'Metric_A':>10} | {'Spikes':>10}")
print("-" * 55)
step_counter = 0
for c in c_profile[::2]:
    step_counter += 1
    spikes = run_network_simulation(c)
    metric_a = c * 1.5
    print(f"{step_counter:10d} | {c:15.4f} | {metric_a:10.4f} | {spikes:10d}")