import numpy as np
from rdkit import Chem
from brian2 import *

# Disable Brian2 code generation cache to prevent path/permission errors in restricted environments
prefs.codegen.target = 'numpy'

# SMILES for Scopolamine
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H](O[C@H]2C3=CC=CC=C3)C(=O)O[C@H]4CO4"
mol = Chem.MolFromSmiles(scopolamine_smiles)

# Neuron model
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.I = 0.9
neuron.tau = 10*ms

# Simulation logic
def estimate_neuro_charge(state_v, fault_factor=0.07):
    return state_v * (1.0 - fault_factor)

# Table output
header = f"{'Step':<6} | {'Voltage':<10} | {'Est_SOC':<10} | {'Rel_Rate':<10} | {'Eff_%':<10}"
print(header)
print("-" * len(header))

for t in range(6):
    v_actual = 0.85 + (t * 0.01)
    est = estimate_neuro_charge(v_actual)
    rel_rate = 1.0 - est
    eff = est * 100
    print(f"{t:<6} | {v_actual:<10.4f} | {est:<10.4f} | {rel_rate:<10.4f} | {eff:<10.2f}")

if mol:
    print(f"\nMolecule Verified: {mol.GetNumAtoms()} atoms detected.")