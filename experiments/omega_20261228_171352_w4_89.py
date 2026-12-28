import numpy as np
from brian2 import *

# Constants for the degradation-powered drone model
dt = 0.1 * ms
duration = 100 * ms

# Define spiking neuron architecture for movement control
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''

# Initialize simulation
G = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
G.I = [0.5, 0.7, 0.9, 1.1, 1.3]
M = StateMonitor(G, 'v', record=True)

run(duration)

# Print results table
print(f"{'Neuron':<10} | {'Mean Voltage':<15} | {'Spike Count':<12}")
print("-" * 40)
for i in range(5):
    mean_v = np.mean(M.v[i])
    spike_count = np.sum(M.v[i] > 0.8)
    print(f"{i:<10} | {mean_v:<15.4f} | {spike_count:<12}")