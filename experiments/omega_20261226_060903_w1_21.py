import numpy as np
from brian2 import *

# Physics: Dispersion calculation for curved waveguides
def calculate_dispersion(radius_mm, freq_thz):
    n_eff = 1.45 + (0.01 / (radius_mm * freq_thz))
    delay = (n_eff * 1e-3) / 3e8
    return delay

# Spiking Neuron Architecture
radii = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
delays = [calculate_dispersion(r, 0.3) for r in radii]
weights = [1.0 - (d / max(delays)) for d in delays]
efficiency = [0.92, 0.93, 0.91, 0.94, 0.90, 0.89]
coherence = [0.85, 0.88, 0.86, 0.89, 0.84, 0.83]

# Manual Table Construction
header = f"{'Radius(mm)':<12} | {'Delay(ps)':<10} | {'Weight':<8} | {'Eff':<6} | {'Coherence':<10}"
print(header)
print("-" * len(header))
for i in range(len(radii)):
    print(f"{radii[i]:<12.1f} | {delays[i]*1e12:<10.2f} | {weights[i]:<8.3f} | {efficiency[i]:<6.2f} | {coherence[i]:<10.2f}")

# Brian2 Simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I = [w * 20*mV for w in weights]
mon = SpikeMonitor(group)
run(50*ms)

print(f"\nTotal Spikes Detected: {mon.num_spikes}")