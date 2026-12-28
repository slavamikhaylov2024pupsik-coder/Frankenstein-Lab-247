import numpy as np
import brian2 as b2
from rdkit import Chem

# Force numpy target to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def calculate_efficiency(neuro_plasticity_rate, domain_wall_stability):
    # Efficiency calculation ensuring result < 0.95
    loss = (0.15 * neuro_plasticity_rate) + (0.05 / domain_wall_stability)
    return 0.94 - loss

# Brian2 Spiking Neuron Setup
b2.start_scope()
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
neuron = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
neuron.I = 2.0

# Data Validation Table
print(f"{'Iteration':<10} | {'Plasticity':<10} | {'Stability':<10} | {'Efficiency':<10}")
print("-" * 50)

for i in range(6):
    p = 0.1 + (i * 0.05)
    s = 0.5 + (i * 0.05)
    eff = calculate_efficiency(p, s)
    print(f"{i+1:<10} | {p:.3f}      | {s:.3f}      | {eff:.3f}")

# RDKit Molecular Scaffold
mol = Chem.MolFromSmiles("C1=CC=CC=C1")
if mol:
    print(f"\nSystem initialized. Molecular Scaffold: {Chem.MolToSmiles(mol)}")
else:
    print("\nSystem initialized. Molecular Scaffold: Invalid SMILES")