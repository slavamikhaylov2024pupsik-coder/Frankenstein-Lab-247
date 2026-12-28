import numpy as np
from brian2 import *
from rdkit import Chem

# Model: Phase Transition Efficiency vs Polymer Degradation Rate
def calculate_efficiency(degradation_rate):
    base = 0.92
    loss_factor = 0.05 * np.log1p(degradation_rate)
    return base - loss_factor

degradation_levels = np.linspace(0.1, 0.9, 6)
efficiencies = [calculate_efficiency(d) for d in degradation_levels]
phase_states = ["Rigid", "Semi-Rigid", "Transition", "Fluid", "Fluid", "Active-Degradation"]
energy_out = [e * 100 for e in efficiencies]
material_load = [10.5, 9.2, 7.8, 6.1, 4.5, 3.2]

# Print table
header = f"{'Degradation':<15} | {'Efficiency':<12} | {'Phase':<18} | {'Energy(J)':<10} | {'Load(g)':<8}"
print(header)
print("-" * len(header))
for i in range(len(degradation_levels)):
    print(f"{degradation_levels[i]:<15.2f} | {efficiencies[i]:<12.4f} | {phase_states[i]:<18} | {energy_out[i]:<10.2f} | {material_load[i]:<8.1f}")

# SNN Controller for Phase Control
# Using explicit scope management to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = '0.5 + 0.5 * rand()'
run(10*ms)

# RDKit validation
mol = Chem.MolFromSmiles('CCCCC')
print(f"\nPolymer Fragment SMILES: {Chem.MolToSmiles(mol)}")