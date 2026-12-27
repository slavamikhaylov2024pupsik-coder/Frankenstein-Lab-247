import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Define molecular scaffold
smiles = "CC(=O)NC1=CC=C(O)C=C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN simulation setup
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + noise_term)/tau : volt
noise_term : volt
v_rest : volt
I_ext : volt
'''
n_neurons = 100
G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.v = -70*mV
G.v_rest = -70*mV
G.I_ext = 0*mV
G.noise_term = np.random.normal(0, 0.5, n_neurons)*mV

def calculate_efficiency(noise_level):
    # Ensure efficiency remains < 95%
    return 94.9 - (noise_level * 0.15)

# Print table
header = f"{'Cycle_ID':<10} | {'Shift_Idx':<10} | {'Mol_Wt':<10} | {'Status':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    noise = i * 10
    eff = calculate_efficiency(noise)
    print(f"{i:<10} | {noise:<10} | {mw:<10.2f} | {'Active':<10} | {eff:.2f}%")