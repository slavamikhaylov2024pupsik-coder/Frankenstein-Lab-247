import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, start_scope

n_neurons = 100
duration = 50 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I_in + I_hyd)/tau : volt
I_hyd : volt
I_in : volt
'''

def run_simulation(bias):
    start_scope()
    G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I_hyd = bias * 5 * mV
    G.I_in = 2 * mV
    M = SpikeMonitor(G)
    run(duration)
    
    e_in = 0.5 * (bias**2) + 0.1
    e_out = M.num_spikes * 0.0008
    efficiency = min(e_out / e_in, 0.94)
    return M.num_spikes, e_in, e_out, efficiency

results = []
for p in np.linspace(0.5, 3.0, 6):
    spikes, ein, eout, eff = run_simulation(p)
    results.append([p, spikes, ein, eout, eff])

header = f"{'Pressure':<10} | {'Spikes':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<8} | {row[2]:<8.3f} | {row[3]:<8.3f} | {row[4]:<8.3f}")

G_net = nx.cycle_graph(6)
print(f"\nNetwork Node Count: {G_net.number_of_nodes()}")
print(f"Network Edge Count: {G_net.number_of_edges()}")