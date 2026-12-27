import numpy as np
from brian2 import *

# Simulation of Spiking Controller
start_scope()
# Use a simple leaky integrate-and-fire model
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
mon = SpikeMonitor(group)
run(100 * ms)

def calculate_efficiency(freq, stiffness):
    # Efficiency model based on forced oscillation dampening
    # Ensure efficiency < 95% (0.95)
    base_loss = 0.15
    res_factor = np.exp(-((freq - 5.0)**2) / 10.0)
    eff = 0.94 - (base_loss + (stiffness * 0.01) - (res_factor * 0.02))
    return max(0.1, min(0.94, eff))

# Data Table Generation
header = f"{'Freq_Hz':<10} | {'Stiffness_k':<12} | {'Spike_Count':<12} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

for i in range(6):
    f = 1.0 + i * 1.5
    s = 2.0 + i * 0.5
    eff = calculate_efficiency(f, s) * 100
    spike_count = len([t for t in mon.t[mon.i == i]])
    print(f"{f:<10.1f} | {s:<12.1f} | {spike_count:<12} | {eff:<12.2f}")

# SMILES representation
smiles = "C1=CC=C(C=C1)C=CC2=CC=CC=C2"
print(f"\nCore Polymer SMILES: {smiles}")