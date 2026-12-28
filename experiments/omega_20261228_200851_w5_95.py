import numpy as np
from rdkit import Chem
from brian2 import *

# Initialize Brian2 simulation environment
prefs.codegen.target = 'numpy'

# Define a simple spiking neural network
N = 10
tau = 10*ms
eqs = '''
dv/dt = (1-v)/tau : 1
'''
group = NeuronGroup(N, eqs, threshold='v>0.8', reset='v=0', method='exact')
group.v = np.random.rand(N)

# Run simulation
run(50*ms)

# Generate molecular data using RDKit
smiles_list = ['CCO', 'CCN', 'CC(=O)O', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O']
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
weights = [mol.GetNumAtoms() for mol in mols]

# Print results table
print(f"{'ID':<5} | {'SMILES':<12} | {'Atoms':<6} | {'Voltage':<8}")
print("-" * 40)
for i in range(5):
    print(f"{i:<5} | {smiles_list[i]:<12} | {weights[i]:<6} | {group.v[i]:.4f}")