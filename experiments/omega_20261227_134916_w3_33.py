import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Model parameters
n_neurons = 100
tau = 20*ms
v_rest = -70*mV
v_reset = -75*mV
v_thresh = -50*mV

# Spiking Neural Network definition
eqs = '''
dv/dt = (v_rest - v) / tau : volt
'''

# Neuron group
neurons = NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact')
neurons.v = v_rest + (np.random.rand(n_neurons) * 10 - 5) * mV

# Monitor
spikemon = SpikeMonitor(neurons)

# Run simulation
run(100*ms)

# Data processing for table
spike_times = spikemon.t / ms
spike_indices = spikemon.i

# Print table of first 10 spikes
print(f"{'Spike Index':<15} | {'Neuron ID':<10} | {'Time (ms)':<10}")
print("-" * 40)
for i in range(min(10, len(spike_times))):
    print(f"{i:<15} | {spike_indices[i]:<10} | {spike_times[i]:<10.2f}")