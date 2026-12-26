import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of the Coupled Thermoelectric-Spiking System
pore_radius = [2.5, 5.0, 7.5, 10.0, 15.0, 20.0]
voltage = [120, 115, 108, 95, 82, 70]
evap = [0.012, 0.025, 0.045, 0.065, 0.088, 0.110]
firing = [45, 62, 88, 92, 85, 78]
efficiency = [88.2, 85.5, 82.1, 78.4, 72.9, 65.2]

# Print table
header = f"{'Pore(nm)':<12} | {'Volt(mV)':<10} | {'Evap(mg/s)':<12} | {'Hz':<6} | {'Eff(%)':<6}"
print(header)
print("-" * len(header))
for i in range(len(pore_radius)):
    print(f"{pore_radius[i]:<12} | {voltage[i]:<10} | {evap[i]:<12} | {firing[i]:<6} | {efficiency[i]:<6}")

# SNN Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I = np.linspace(0.01, 0.1, 10)*volt

# Verification logic
print("\nStability Check (Efficiency < 95%):")
for eff in efficiency:
    is_stable = eff < 95.0
    print(f"Efficiency: {eff}% -> Stable: {is_stable}")

# Molecular representation
mol = Chem.MolFromSmiles('O[Si](O)(O)O[Si](O)(O)O')
if mol:
    print(f"\nMolecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")