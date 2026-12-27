import numpy as np
from brian2 import *

# Constants for the Meta-Material Response
def calculate_efficiency(freq, stiffness):
    # Efficiency model based on forced oscillation dampening
    base_loss = 0.05
    res_factor = np.exp(-((freq - 5.0)**2) / 10.0)
    return 1.0 - (base_loss + (stiffness * 0.01) - (res_factor * 0.02))

# Simulation of Spiking Controller
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
mon = SpikeMonitor(group)
run(100 * ms)

# Data Table Generation (Manual formatting to avoid pandas dependency)
header = f"{'Freq_Hz':<10} | {'Stiffness_k':<12} | {'Spike_Count':<12} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

for i in range(6):
    f = 1.0 + i * 1.5
    s = 2.0 + i * 0.5
    eff = calculate_efficiency(f, s) * 100
    spike_count = len([t for t in mon.t[mon.i == i]])
    print(f"{f:<10.1f} | {s:<12.1f} | {spike_count:<12} | {eff:<12.2f}")

# SMILES representation of the core polymer unit
smiles = "C1=CC=C(C=C1)C=CC2=CC=CC=C2"
print(f"\nCore Polymer SMILES: {smiles}")