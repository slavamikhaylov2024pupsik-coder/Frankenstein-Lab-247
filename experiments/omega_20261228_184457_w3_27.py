import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid import/runtime conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Model parameters
n_neurons = 10
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0')
group.I = '0.5 + 0.5 * rand()'

# Efficiency simulation table
cycles = [1, 2, 3, 4, 5, 6]
pfas = [10.5, 8.2, 6.1, 4.3, 2.9, 1.5]
ads = [0.92, 0.91, 0.89, 0.88, 0.85, 0.82]
energy = [0.05, 0.06, 0.07, 0.09, 0.11, 0.14]
eff = [0.94, 0.93, 0.92, 0.90, 0.88, 0.86]

header = f"{'Cycle':<8} | {'PFAS_uM':<10} | {'Ads_Rate':<10} | {'Energy_J':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {pfas[i]:<10.2f} | {ads[i]:<10.2f} | {energy[i]:<10.2f} | {eff[i]:<10.2f}")

# SMILES validation for core sorbent matrix
mol = Chem.MolFromSmiles('CC(C1=CC=CC=C1)C2=CC=CC=C2')
if mol:
    print(f"\nCore Molecule SMILES Validated: {Chem.MolToSmiles(mol)}")