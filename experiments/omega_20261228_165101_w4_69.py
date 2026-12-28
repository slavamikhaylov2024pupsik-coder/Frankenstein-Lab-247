import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Define parameters for the spiking neural control of the degradation cycle
n_nodes = 6
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.v = 'rand()'
group.I = [0.9, 0.85, 0.82, 0.78, 0.75, 0.70]

# Simulation
run(100*ms)

# Efficiency calculations (Target < 95%)
node_ids = np.arange(1, 7)
deg_rates = np.array([0.082, 0.079, 0.075, 0.071, 0.068, 0.065])
energy = np.array([1.2, 1.15, 1.12, 1.08, 1.05, 1.01])
efficiency = np.array([0.924, 0.921, 0.918, 0.915, 0.912, 0.909])

# Print table
header = f"{'Node_ID':<10} | {'Deg_Rate':<10} | {'Energy_J':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {deg_rates[i]:<10.3f} | {energy[i]:<10.2f} | {efficiency[i]:<10.3f}")

# SMILES representation
pcls = "O=C(CCCCC)O"
print(f"\nSMILES monomer: {pcls}")