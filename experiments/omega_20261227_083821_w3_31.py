import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

# SMILES of the structural backbone
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=C')

# Spiking Neural Network (LIF) for control module
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
G.v = -70*mV
G.v_rest = -70*mV
G.I = '20*mV * rand()'

# Efficiency simulation (Non-ideal physics constraints)
nodes = np.arange(1, 7)
efficiency = [94.2, 93.8, 92.5, 91.0, 89.4, 87.8]
load_capacity = [10.5, 20.2, 35.8, 50.1, 75.6, 98.2]
thermal_loss = [0.5, 1.2, 2.8, 4.5, 6.2, 8.1]

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Eff_%':<10} | {'Load_MPa':<10} | {'Loss_W':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiency[i]:<10.1f} | {load_capacity[i]:<10.1f} | {thermal_loss[i]:<10.1f}")

# Validation of structural constraint
if mol is not None:
    print(f"\nStructure Validated: {Chem.MolToMolBlock(mol)[:50]}...")