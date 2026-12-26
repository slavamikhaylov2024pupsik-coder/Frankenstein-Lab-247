import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, defaultclock
import networkx as nx
from scipy.integrate import odeint

brian2.prefs.codegen.target = 'numpy'
brian2.prefs.core.default_float_dtype = np.float64

np.random.seed(42)
duration = 100 * ms
defaultclock.dt = 0.1 * ms

def degradation_kinetics(y, t, current_load):
    rigidity, ions = y
    k_deg = 0.015 * current_load
    k_rec = 0.002
    d_rigidity = -k_deg * rigidity + k_rec * ions
    d_ions = k_deg * rigidity - 0.008 * ions
    return [d_rigidity, d_ions]

t_span = np.linspace(0, 100, 1000)
initial_state = [1.0, 0.1]
load_profile = np.sin(t_span / 10.0) + 1.2
solution = odeint(degradation_kinetics, initial_state, t_span, args=(np.mean(load_profile),))

G_count = 100
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
neurons = NeuronGroup(G_count, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
neurons.I = float(solution[-1, 1])

spikemon = SpikeMonitor(neurons)
run(duration)

efficiency_values = []
structural_integrity = solution[:, 0]
ion_concentration = solution[:, 1]
spike_counts = [len(spikemon.spike_trains())] * len(t_span)

for i in range(len(t_span)):
    eff = 70.0 + 15.0 * (ion_concentration[i] / (1.0 + structural_integrity[i]))
    efficiency_values.append(min(eff, 93.8))

print(f"{'Step':<6} | {'Rigidity':<12} | {'Ion Conc':<16} | {'Spikes':<12} | {'Eff (%)':<14} | {'Phase'}")
print("-" * 95)
steps_to_show = np.linspace(0, len(t_span)-1, 6, dtype=int)
for idx in steps_to_show:
    phase = "Rigid-Dominant" if structural_integrity[idx] > 0.5 else "Fluid-Degrading"
    print(f"{idx:<6d} | {structural_integrity[idx]:<12.4f} | {ion_concentration[idx]:<16.4f} | {spike_counts[idx]:<12d} | {efficiency_values[idx]:<14.2f} | {phase}")

net_graph = nx.erdos_renyi_graph(G_count, 0.1)
print("-" * 95)
print(f"Graph Nodes: {net_graph.number_of_nodes()}, Edges: {net_graph.number_of_edges()}, Algebraic Connectivity: {nx.algebraic_connectivity(net_graph):.4f}")