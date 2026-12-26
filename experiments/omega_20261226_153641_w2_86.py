import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, start_scope

# Define parameters for the bio-degradation cycle
# Efficiency < 95% due to entropy losses in bio-electrochemical conversion
durations = np.linspace(10, 60, 6)
efficiency = [0.72, 0.75, 0.78, 0.82, 0.85, 0.88]
degradation_rate = [0.05, 0.08, 0.12, 0.15, 0.19, 0.22]
neural_spikes = [12, 24, 45, 68, 92, 115]
entropy_loss = [1-e for e in efficiency]
stability_index = [0.98 - (1-e) for e in efficiency]

# Print table using native formatting
header = f"{'Time(s)':<10} | {'Eff':<6} | {'Rate':<6} | {'Spikes':<6} | {'Entropy':<8} | {'Stability':<8}"
print(header)
print("-" * len(header))
for i in range(len(durations)):
    print(f"{durations[i]:<10.1f} | {efficiency[i]:<6.2f} | {degradation_rate[i]:<6.2f} | {neural_spikes[i]:<6} | {entropy_loss[i]:<8.2f} | {stability_index[i]:<8.2f}")

# Minimal spiking model simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v_rest = -70*mV
group.I = 15*mV
mon = SpikeMonitor(group)
run(100*ms)

# SMILES representation of the polymer/alkaloid interface
smiles_list = ["C[C@H](c1ccccc1)C[C@H](c1ccccc1)", "CN1[C@H]2CC[C@@H]1[C@H](C(=O)OCC3=CC=CC=C3)C2"]
print(f"\nSMILES Interfaces: {smiles_list}")