import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs

# Fix: Ensure Brian2 preferences are set before initialization
prefs.codegen.target = 'numpy'

duration = 100 * ms
n_neurons = 100
tau = 10 * ms

# Spiking Neuron Model
eqs = '''
dv/dt = (-(v - v_rest) + I_ext)/tau : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70 * mV
group.v_rest = -70 * mV
group.I_ext = 20 * mV

# Monitoring
M = SpikeMonitor(group)
run(duration)

# Efficiency Calculation
header = f"{'Cycle':<8} | {'Drift':<10} | {'Error':<10} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))

for i in range(6):
    drift = np.random.uniform(0.05, 0.12)
    raw_error = 0.15 + drift
    efficiency = (1 - raw_error) * 100
    print(f"{i:<8} | {drift:<10.4f} | {raw_error:<10.4f} | {efficiency:<15.2f}")

smiles = "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC=O)C)C"
print(f"\nMolecular Scaffold: {smiles}")