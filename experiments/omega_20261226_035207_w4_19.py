import numpy as np
from brian2 import *

# Simulation parameters
duration = 100 * ms
N = 10
tau = 10 * ms

# Define a simple Leaky Integrate-and-Fire neuron group
eqs = '''
dv/dt = (1 - v) / tau : 1
'''
neurons = NeuronGroup(N, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.v = np.random.rand(N)

# Record spikes
spikemon = SpikeMonitor(neurons)

# Run simulation
run(duration)

# Process data into a table
data = []
for i in range(min(len(spikemon.t), 10)):
    data.append([float(spikemon.t[i]), int(spikemon.i[i])])

# Print table
print(f"{'Time (s)':<15} | {'Neuron ID':<10}")
print("-" * 30)
for row in data:
    print(f"{row[0]:<15.4f} | {row[1]:<10}")