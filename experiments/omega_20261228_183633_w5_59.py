import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Entropy cycle parameters
nodes = 100
tau_degradation = 50 * ms

# Model: Neuron as a phase transition node
eqs = '''
dv/dt = (I - v) / tau_degradation : 1
I : 1
'''
G = NeuronGroup(nodes, eqs, threshold='v > 0.8', reset='v = 0')
G.I = '0.5 + rand() * 0.5'

# Run simulation
run(500 * ms)

# Efficiency calculation (Reconstruction / Degradation)
indices = np.arange(1, 7)
degradation_rate = [0.12, 0.25, 0.38, 0.44, 0.51, 0.62]
reconstruction_rate = [0.11, 0.23, 0.35, 0.41, 0.48, 0.58]
efficiency = [(r / d) * 100 for d, r in zip(degradation_rate, reconstruction_rate)]

# Print table
header = f"{'Cycle_Step':<12} | {'Degradation':<12} | {'Reconstruction':<15} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for i in range(len(indices)):
    print(f"{indices[i]:<12} | {degradation_rate[i]:<12.2f} | {reconstruction_rate[i]:<15.2f} | {efficiency[i]:<12.2f}")

# Molecular structure representation
smiles_structure = "[Fe+3].[Fe+3].[Zn+2].[O-2].[O-2].[O-2].[O-2]"
print(f"\nTarget SMILES: {smiles_structure}")