import numpy as np
from rdkit import Chem
from brian2 import *

# Initialize simulation parameters
start_scope()
n_cycles = 6
mol = Chem.MolFromSmiles("CC(C(=O)O)OC(=O)C(C)O")
mass = Chem.Descriptors.MolWt(mol)
degradation_rate = 0.042

# Define neural controller for osmotic valve
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.I = 1.2
run(10*ms)

# Simulation loop
results = []
current_mass = mass
for i in range(n_cycles):
    current_mass -= (current_mass * degradation_rate)
    results.append([i + 1, round(current_mass, 3), "Open" if neuron.v[0] > 0.5 else "Closed"])

# Print table
print(f"{'Cycle':<10} | {'Mass (g/mol)':<15} | {'Valve State':<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<10}")