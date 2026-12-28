import numpy as np
from brian2 import *

# Initialize simulation environment
prefs.codegen.target = 'numpy'
start_scope()

# Parameters for Topological Neuromorphic Actuator (TNA)
N_NEURONS = 10
tau = 10 * ms
eqs = '''
dv/dt = (-(v) + I) / tau : 1
I : 1
'''

# Create neuron group
neurons = NeuronGroup(N_NEURONS, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.v = 0
neurons.I = '0.5 + 0.5 * rand()'

# Run simulation
mon = StateMonitor(neurons, 'v', record=True)
run(50 * ms)

# Generate and print table
print(f"{'Neuron ID':<12} | {'Final Voltage':<15} | {'Status':<10}")
print("-" * 45)
for i in range(5):
    v_val = mon.v[i, -1]
    status = "Active" if v_val > 0.1 else "Resting"
    print(f"{i:<12} | {v_val:<15.4f} | {status:<10}")