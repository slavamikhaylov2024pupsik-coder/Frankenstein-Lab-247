import numpy as np
from brian2 import ms, second, NeuronGroup, Synapses, run
from rdkit import Chem

# Simulation parameters
tau_pre = 20 * ms
tau_post = 20 * ms
A_pre = 0.01
A_post = -A_pre * 1.05

# Define NeuronGroup with valid Brian2 syntax
N = 100
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = 'rand()'

# Data structure
headers = ["Component", "Efficiency_Percent", "Latency_ms", "Stability_Index"]
data = [
    ["Memristor_Crossbar", 92.1, 0.5, 0.98],
    ["STDP_Engine", 88.5, 1.2, 0.94],
    ["Domain_Adapter", 94.2, 0.8, 0.91],
    ["I/O_Buffer", 91.0, 0.3, 0.99],
    ["Power_Controller", 89.8, 2.5, 0.85],
    ["Thermal_Sink", 87.4, 5.0, 0.88]
]

# Print table
print(f"{headers[0]:<20} | {headers[1]:<18} | {headers[2]:<10} | {headers[3]:<15}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<18} | {row[2]:<10} | {row[3]:<15}")

# RDKit processing
mol_smiles = "O=[W]=O"
mol = Chem.MolFromSmiles(mol_smiles)
if mol:
    print(f"\nCore Substrate SMILES: {Chem.MolToSmiles(mol)}")