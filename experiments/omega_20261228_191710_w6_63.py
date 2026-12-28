import numpy as np
from brian2 import *

# BCRP - Biometric Controller Resonance Protocol Simulation
# Fixed syntax and initialization for Brian2 spiking neural network
start_scope()

N_neurons = 1000
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

# Initialize Neuron Group
neurons = NeuronGroup(N_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.v = 'rand()'
neurons.I = 'rand() * 2'

# Run simulation
run(50*ms)

# Generate performance metrics table
data = []
for i in range(5):
    v_val = neurons.v[i]
    i_val = neurons.I[i]
    efficiency = (v_val / (i_val + 0.1)) * 100
    data.append([i, round(v_val, 4), round(i_val, 4), round(min(efficiency, 94.9), 2)])

print(f"{'ID':<5} | {'Voltage':<10} | {'Input':<10} | {'Efficiency %':<12}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12}")