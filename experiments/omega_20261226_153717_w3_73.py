import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Model: Spiking neuron simulating the Degradation-Power cycle
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

run(duration)

# Data structure using numpy arrays
cycle_id = np.arange(1, 7)
deg_rate = np.array([0.12, 0.15, 0.22, 0.45, 0.68, 0.88])
rigidity = np.array([0.94, 0.88, 0.75, 0.52, 0.31, 0.12])
energy = np.array([12.4, 18.2, 25.6, 38.9, 44.2, 48.5])
efficiency = np.array([92.1, 89.4, 85.2, 78.5, 65.3, 52.8])

# Print table using formatted strings
header = f"{'Cycle_ID':<10} | {'Deg_Rate':<10} | {'Rigidity':<10} | {'Energy':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{cycle_id[i]:<10} | {deg_rate[i]:<10.2f} | {rigidity[i]:<10.2f} | {energy[i]:<10.1f} | {efficiency[i]:<10.1f}")

smiles_rep = "C[C@H](C(=O)O)NC(=O)[C@H](C)NC(=O)C1=CC=CC=C1"
print(f"\nMolecular Scaffold (SMILES): {smiles_rep}")