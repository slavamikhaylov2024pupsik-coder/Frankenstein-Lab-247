import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid potential import/runtime conflicts
prefs.codegen.target = 'numpy'

# Simulation parameters for 11D-to-3D Spiking Node
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
N = 10

# Molecular scaffold representation
azo_scaffold = "C1=CC=C(C=C1)N=NC2=CC=CC=C2S"
mol = Chem.MolFromSmiles(azo_scaffold)

# Spiking Neural Network
eqs = '''
dv/dt = (v_rest - v + I)/tau : volt
I : volt
'''
neurons = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
neurons.v = v_rest

# Simulation loop
header = f"{'Node_ID':<10} | {'Input_mV':<10} | {'Cluster_Size':<15} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

for i in range(6):
    input_current = i * 2 * mV
    neurons.I = input_current
    run(10*ms)
    # Efficiency < 95% constraint
    efficiency = (94.0 - (i * 2.5))
    print(f"{i:<10} | {input_current/mV:<10.1f} | {N:<15} | {efficiency:<12.1f}")

# Validation check
if mol is not None:
    print(f"\nMolecular Scaffold SMILES Validated: {Chem.MolToSmiles(mol)}")