import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms

# Constants for NV-center degradation model
fluence = np.linspace(1e9, 1e17, 6) 
degradation_rate = 1e-12 

def calculate_efficiency(f):
    # Modeling effective aperture degradation vs energy harvesting
    # efficiency < 95% constraint
    base = 0.94
    loss = (f * degradation_rate) / 1e15
    return max(0.1, base - loss)

# SNN setup for cycle stabilization
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

effs = [calculate_efficiency(f) for f in fluence]
states = ['Stable', 'Stress', 'Adaptive', 'Degraded', 'Critical', 'Recovery']

# Print table without pandas
header = f"{'Fluence (n/cm^2)':<20} | {'Efficiency':<10} | {'State':<10}"
print(header)
print("-" * len(header))
for i in range(len(fluence)):
    print(f"{fluence[i]:<20.2e} | {effs[i]:<10.4f} | {states[i]:<10}")

# Chemical representation (SMILES for potential organic ligand)
smiles = "C1=CC=C(C(=C1)O)C(=O)O"
print(f"\nLigand_SMILES: {smiles}")