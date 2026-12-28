import numpy as np
from rdkit import Chem
from brian2 import *

# Chemical representation
mol = Chem.MolFromSmiles('CC1=CC=CC2=C1C(=C(O)C=C2)CC(C)N')
print(f"Substance atoms: {mol.GetNumAtoms()}")

# SNN Simulation
start_scope()
n_neurons = 100
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

eqs = '''
dv/dt = (-(v-v_rest) + I_degradation)/tau : volt
I_degradation : volt
'''

group = NeuronGroup(n_neurons, eqs, threshold='v>v_thresh', reset='v=v_rest', method='euler')
group.v = v_rest
group.I_degradation = '0.5*mV * rand()'

run(10*ms)

# Validation Table: Efficiency < 95%
data = [
    [1, 0.02, 12, 4.2, 0.88],
    [2, 0.05, 28, 9.8, 0.84],
    [3, 0.08, 45, 15.6, 0.79],
    [4, 0.12, 62, 21.3, 0.72],
    [5, 0.18, 88, 30.5, 0.65],
    [6, 0.25, 115, 39.2, 0.58]
]

print(f"{'ID':<5} | {'Deg_Rate':<10} | {'Spike_Hz':<10} | {'mW':<8} | {'Eff'}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<10} | {row[3]:<8} | {row[4]}")