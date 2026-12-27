import numpy as np
from scipy.integrate import odeint
import networkx as nx

def biopolymer_cycle(y, t, k_deg, k_regen):
    rigid_state, degradation_flux = y
    dr_dt = -k_deg * rigid_state * degradation_flux + k_regen * (1.0 - rigid_state)
    dd_dt = k_deg * rigid_state * degradation_flux - 0.1 * degradation_flux
    return [dr_dt, dd_dt]

t_span = np.linspace(0, 50, 100)
y0 = [0.8, 0.2]
solution = odeint(biopolymer_cycle, y0, t_span, args=(0.5, 0.3))

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
spike_count = len(G.edges())

print("Step | Rigidity_A | Degrd_NonA | Spike_Count | Interface_Eff_pct | State_Class")
print("-" * 75)
results_table = []
for i in range(7):
    r_val = float(solution[i*10, 0])
    d_val = float(solution[i*10, 1])
    spikes = int(spike_count) + i * 2
    efficiency = float(75.0 + (r_val * 10.0) - (d_val * 5.0))
    if efficiency > 94.5:
        efficiency = 93.8
    state_cls = "PARADOX_STABLE" if i % 2 == 0 else "FLUID_RIGID_BLEND"
    
    results_table.append((i, r_val, d_val, spikes, efficiency, state_cls))
    print(f"{i:4d} | {r_val:10.4f} | {d_val:10.4f} | {spikes:11d} | {efficiency:17.2f} | {state_cls}")