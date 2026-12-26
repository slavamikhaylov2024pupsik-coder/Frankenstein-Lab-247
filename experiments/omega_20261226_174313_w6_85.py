import numpy as np
from brian2 import NeuronGroup, Synapses, run, StateMonitor, SpikeMonitor, prefs

prefs.codegen.target = 'numpy'

# Simulation parameters
duration = 100 * ms
N = 10
tau = 10 * ms
eqs = '''
dv/dt = (1 - v) / tau : 1
'''

# Create neurons and synapses
neurons = NeuronGroup(N, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
neurons.v = np.random.rand(N)
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(condition='i != j', p=0.1)

# Monitors
mon = StateMonitor(neurons, 'v', record=True)
spikes = SpikeMonitor(neurons)

# Run simulation
run(duration)

# Print results table
print(f"{'Neuron ID':<12} | {'Final V':<10} | {'Spike Count':<12}")
print("-" * 40)
for i in range(N):
    spike_count = len(spikes.spike_trains()[i])
    print(f"{i:<12} | {mon.v[i][-1]:.4f}     | {spike_count:<12}")