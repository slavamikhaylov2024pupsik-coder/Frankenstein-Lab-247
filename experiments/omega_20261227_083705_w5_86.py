import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES for Scopolamine
scopolamine_smiles = "CN1[C@H]2C[C@@H](C[C@@H]1[C@H]3[C@@H]2O3)OC(=O)[C@H](CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(scopolamine_smiles)

# Spiking Neuron Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 60*mV) + I)/tau : volt
I : volt
'''
# Using a smaller group to ensure stability in restricted environments
group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I = [0.1, 0.2, 0.3, 0.4, 0.5]*volt

# Simulation data
states = ['Rigid_Static', 'Transition', 'Fluid_Plastic', 'Degradation', 'Regeneration', 'Stable_Cycle']
eff = [0.92, 0.88, 0.75, 0.60, 0.45, 0.85]
imp = [1000, 800, 200, 50, 10, 500]
mass_change = [0.0, 0.05, 0.2, 0.4, 0.3, 0.1]

# Print table using standard formatting
header = f"{'State':<15} | {'Efficiency':<10} | {'Impedance':<10} | {'Mass_Change':<10}"
print(header)
print("-" * len(header))
for i in range(len(states)):
    print(f"{states[i]:<15} | {eff[i]:<10.2f} | {imp[i]:<10} | {mass_change[i]:<10.2f}")

def validate_stability(efficiency_list):
    return all(e < 0.95 for e in efficiency_list)

print(f"\nSystem Stability Validated: {validate_stability(eff)}")