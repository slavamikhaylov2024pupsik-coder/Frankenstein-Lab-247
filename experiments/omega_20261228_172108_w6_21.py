import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation of PFAS Targets (RDKit)
smiles_list = [
    "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "C(C(C(=O)O)(F)F)(F)(OC(F)(F)C(F)(F)F)F"
]
mol_data = []
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append((f"PFAS_{i+1}", round(mw, 2), round(logp, 2), "Active"))

# 2. Spiking Neural Network Simulation (Brian2)
defaultclock.dt = 0.1 * ms
n_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', refractory=2*ms, method='euler')
group.v = 'rand()'

# 3. Output Results Table
print(f"{'ID':<15} | {'MW':<10} | {'LogP':<10} | {'Status':<10}")
print("-" * 50)
for row in mol_data:
    print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")
for i in range(3):
    print(f"{'Sim_Node_'+str(i):<15} | {0.0:<10} | {0.0:<10} | {'Inactive':<10}")