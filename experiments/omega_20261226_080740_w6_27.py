import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize Brian2 simulation
start_scope()
prefs.codegen.target = 'numpy'

# Define a simple neuron group
tau = 10*ms
eqs = '''
dv/dt = (1-v)/tau : 1
'''
G = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='exact')
G.v = 'rand()'

# Run simulation
run(50*ms)

# Generate molecular data using RDKit
smiles_list = ['CCO', 'c1ccccc1', 'CCN', 'CC(=O)O', 'c1ccncc1']
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([i, smi, mw, logp, G.v[i]])

# Print table
print(f"{'ID':<5} | {'SMILES':<10} | {'MolWt':<8} | {'LogP':<6} | {'Voltage':<8}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<8.2f} | {row[3]:<6.2f} | {row[4]:<8.4f}")