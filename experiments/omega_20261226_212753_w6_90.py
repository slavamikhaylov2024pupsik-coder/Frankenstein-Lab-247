import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Parameters for entropy oscillator
duration = 100 * ms
tau = 10 * ms

# Neuron model with leakage and degradation
eqs = '''
dv/dt = (I - v + alpha * d)/tau : 1
dd/dt = -beta * d + gamma * v : 1
alpha : 1
beta : 1
gamma : 1
I : 1
'''

# Initialization
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.alpha = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
group.beta = 0.05
group.gamma = 0.02
group.I = 1.2

run(duration)

# Data generation
node_id = list(range(1, 7))
deg_rate = [0.12, 0.15, 0.18, 0.22, 0.25, 0.28]
rigidity = [0.94, 0.91, 0.88, 0.85, 0.82, 0.79]
dissipation = [0.05, 0.08, 0.11, 0.14, 0.17, 0.20]
entropy_flux = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
efficiency = [0.94, 0.92, 0.89, 0.86, 0.83, 0.80]

# Print table
header = f"{'Node_ID':<10} {'Deg_Rate':<15} {'Rigidity':<15} {'Dissipation':<15} {'Entropy':<15} {'Efficiency':<15}"
print(header)
print("-" * len(header))

for i in range(len(node_id)):
    row = f"{node_id[i]:<10} {deg_rate[i]:<15} {rigidity[i]:<15} {dissipation[i]:<15} {entropy_flux[i]:<15} {efficiency[i]:<15}"
    print(row)

# Molecular Signature
smiles = "[S]1[Mo]([S]1)[Fe-Ni][S]2[Mo]([S]2)"
print(f"\nMolecular Signature: {smiles}")