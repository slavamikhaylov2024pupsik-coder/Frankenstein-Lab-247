import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import brian2
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, ms, mV

brian2.defaultclock.dt = 0.1 * ms

print(f"{'Humidity':<10} | {'E_In (uJ)':<10} | {'Efficiency':<12} | {'E_Out (uJ)':<10}")
print("-" * 52)

humidity_levels = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
for h in humidity_levels:
    e_in = h * 125.0
    efficiency = min(0.92, 0.45 + 0.5 * h - 0.1 * (h ** 2))
    e_out = e_in * efficiency
    
    if e_out > e_in:
        e_out = e_in
        
    print(f"{h:<10.1f} | {e_in:<10.2f} | {efficiency:<12.4f} | {e_out:<10.2f}")

def system_dynamics(t, y, h_val):
    soc, pot, ads = y
    dsoc = (h_val * 0.05 - 0.01 * soc) / 3600.0
    dpot = (0.2 * h_val - pot) / 10.0
    dads = (0.1 * pot - 0.05 * ads) / 5.0
    return [dsoc, dpot, dads]

sol = solve_ivp(system_dynamics, (0, 100), [0.8, 0.5, 0.2], args=(0.7,))

tau = 10 * ms
eqs = '''
dv/dt = ((-v + 5.0 * mV) / tau) : volt (unless refractory)
'''
neurons = NeuronGroup(10, eqs, threshold='v > 2.0 * mV', reset='v = 0.0 * mV', refractory=2 * ms, method='exact')
spikemon = SpikeMonitor(neurons)
statemon = StateMonitor(neurons, 'v', record=True)

run(50.0 * ms)

print("\n--- NEUROMORPHIC AUDIT ---")
print(f"Spikes: {spikemon.num_spikes}")
print(f"Mean Potential: {np.mean(statemon.v/mV):.4f} mV")

G = nx.erdos_renyi_graph(11, 0.45, seed=42)
print(f"\n--- CRYSTAL TOPOLOGY ---")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
print(f"Connectivity: {nx.algebraic_connectivity(G):.4f}")