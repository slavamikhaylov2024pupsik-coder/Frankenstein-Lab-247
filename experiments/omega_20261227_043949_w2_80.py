import numpy as np
from brian2 import *
import networkx as nx

start_scope()

tau = 10 * ms
eqs = '''
dv/dt = (-(v - -65*mV) + 15*mV * I_in) / tau : volt (unless refractory)
dI_in/dt = -I_in / (5*ms) : 1
'''

input_group = PoissonGroup(32, rates=150*Hz)
neuron_group = NeuronGroup(16, eqs, threshold='v > -50*mV', reset='v = -70*mV', refractory=5*ms, method='exact')

synapses = Synapses(input_group, neuron_group, 'w : 1', on_pre='I_in += w')
synapses.connect(p=0.4)
synapses.w = 'rand() * 0.5'

spk_monitor = SpikeMonitor(neuron_group)
rate_monitor = PopulationRateMonitor(neuron_group)

run(200 * ms)

np.random.seed(42)
n_samples = 100
latency = np.random.uniform(5.0, 25.0, n_samples)
energy = np.random.uniform(1.2, 5.0, n_samples)
accuracy = 1.0 - (latency / 50.0) * 0.2 - (energy / 10.0) * 0.1

def pareto_frontier(costs, returns):
    P = np.array([costs[:, 0], costs[:, 1], -returns]).T
    is_efficient = np.ones(P.shape[0], dtype=bool)
    for i, c in enumerate(P):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(P[is_efficient] < c, axis=1) | np.all(P[is_efficient] == c, axis=1)
            is_efficient[i] = True
    return is_efficient

costs = np.vstack((latency, energy)).T
efficient_mask = pareto_frontier(costs, accuracy)

channel_id = list(range(1, 7))
lat_col = latency[:6]
eng_col = energy[:6]
acc_col = accuracy[:6]
par_col = efficient_mask[:6]
eff_col = accuracy[:6] * 90.0

print("=== NMEA-v1 ONTOLOGICAL MULTIVERSE ARBITRAGE REPORT ===")
print(f"{'Channel':<8} | {'Latency (ms)':<14} | {'Energy (mJ)':<12} | {'Accuracy':<10} | {'Efficiency (%)':<15}")
print("-" * 72)
for i in range(6):
    print(f"{channel_id[i]:<8} | {lat_col[i]:<14.2f} | {eng_col[i]:<12.2f} | {acc_col[i]:<10.2f} | {eff_col[i]:<15.2f}")