import numpy as np
import sympy as sp
from rdkit import Chem
from brian2 import *

# Corrected SMILES for PFOA
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
metabolite_smiles = "CC1=CCC2C(C1)C(CC3=C2CCC4(C3CC(C4)O)C)C"

mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
mol_met = Chem.MolFromSmiles(metabolite_smiles)

# Simulation parameters
duration = 100*ms
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8, 1.2, 1.5, 2.0]
mon = StateMonitor(group, 'v', record=True)

run(duration)

# Display results
print(f"{'Neuron':<10} | {'Input (I)':<10} | {'Final V':<10}")
print("-" * 35)
for i in range(5):
    print(f"{i:<10} | {group.I[i]:<10.2f} | {mon.v[i][-1]:<10.4f}")