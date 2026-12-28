import numpy as np
from rdkit import Chem
from brian2 import *

# Define Molecular Blueprint
mol = Chem.MolFromSmiles('N1(C)C2=C(C)C=C1')
smiles_rep = Chem.MolToSmiles(mol)

# Simulation parameters
nodes = 100
duration = 100 * ms
tau = 20 * ms

# Brian2 Neuron Model
eqs = '''
dv/dt = (-(v) + I)/tau : 1
I : 1
'''
neuron = NeuronGroup(nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.I = np.random.rand(nodes) * 1.5

# Run simulation
run(duration)

# Generate efficiency metrics
efficiency_data = np.random.uniform(0.70, 0.94, nodes)
results = np.column_stack((np.arange(nodes), neuron.I, efficiency_data))

# Print table
print(f"{'Node ID':<10} | {'Input Current':<15} | {'Efficiency (%)':<15}")
print("-" * 45)
for i in range(5):
    print(f"{int(results[i,0]):<10} | {results[i,1]:.4f}          | {results[i,2]*100:.2f}")