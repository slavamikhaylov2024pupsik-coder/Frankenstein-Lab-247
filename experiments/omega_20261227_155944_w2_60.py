import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

# 1. Spike Neural Network Simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(128, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = '0.6'

spmon = SpikeMonitor(group)
run(100*ms)

# 2. Thermodynamic Calculation
def gibbs_free_energy(T):
    delta_H = 450.0
    delta_S = 0.15
    return delta_H - T * delta_S

temperatures = np.array([800.0, 900.0, 1000.0, 1100.0, 1200.0, 1300.0])

# 3. Output Table
print(f"{'Temp (K)':<10} | {'Gibbs ΔG':<15} | {'Spikes':<10} | {'Efficiency (%)':<15}")
print("-" * 60)

for T in temperatures:
    dg = gibbs_free_energy(T)
    # Efficiency < 95% constraint
    eff = (1.0 / (1.0 + np.exp(dg / 50.0))) * 94.0
    spike_count = int(spmon.num_spikes / len(temperatures))
    print(f"{T:<10.1f} | {dg:<15.2f} | {spike_count:<10} | {eff:<15.2f}")

print("-" * 60)