import numpy as np
from brian2 import *

# Reset Brian2 scope to avoid conflicts
start_scope()

# Parameters
cycles = 6
degradation_rate = [0.12, 0.15, 0.18, 0.22, 0.25, 0.28]
efficiency = [94.2, 93.8, 92.5, 91.1, 89.4, 87.9]
reconstruction_energy = [0.55, 0.62, 0.71, 0.84, 0.95, 1.12]

# Spiking simulation
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
run(100*ms)

# Output table
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Energy_J':<10}"
print(header)
print("-" * len(header))
for i in range(cycles):
    print(f"{i+1:<10} | {degradation_rate[i]:<12.2f} | {efficiency[i]:<10.1f} | {reconstruction_energy[i]:<10.2f}")

# Molecular Scaffold
smiles = "C(COCCO)OC1=CC=C(C=C1)O"
print(f"\nMolecular Scaffold SMILES: {smiles}")