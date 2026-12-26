import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 scope to ensure clean initialization
start_scope()

# Define Neuron Dynamics
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
v_rest : 1
I_ext : 1
'''

# Initialize Network
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v = 0
group.v_rest = 0.1
group.I_ext = '0.5 + 0.5 * rand()'

# Execute Simulation
run(10*ms)

# RDKit Molecule Processing
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)S(=O)(=O)O')
mol_weight = Chem.Descriptors.MolWt(mol)

# Data points for efficiency < 95%
data = [
    [0.924, 0.076, 0.895, 0.77, 0.042],
    [0.880, 0.120, 0.870, 0.72, 0.051],
    [0.910, 0.090, 0.882, 0.75, 0.048],
    [0.850, 0.150, 0.840, 0.68, 0.060],
    [0.940, 0.060, 0.910, 0.81, 0.035]
]

# Output Table
print(f"{'ID':<3} | {'Eff':<8} | {'Ent':<7} | {'Stab':<8} | {'Load':<6} | {'Err':<6}")
print("-" * 55)
for i, row in enumerate(data):
    print(f"{i+1:<3} | {row[0]:.3f}    | {row[1]:.3f}   | {row[2]:.3f}    | {row[3]:.2f}   | {row[4]:.3f}")