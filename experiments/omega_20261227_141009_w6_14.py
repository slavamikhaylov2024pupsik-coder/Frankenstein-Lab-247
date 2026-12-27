import numpy as np
from rdkit import Chem
from brian2 import *
from scipy.optimize import minimize
import sympy as sp

# BGL (Bio-Graphene Lattice) structure simulation
def simulate_bgl_efficiency(bias_voltage, impurity_density):
    # Physics: Efficiency based on flat-band resonance in layered structures
    # E = 1 - (Thermal_Noise / (Coupling_Strength * Bias))
    coupling = 0.85
    thermal_noise = 0.05
    efficiency = 1 - (thermal_noise / (coupling * bias_voltage)) - (impurity_density * 0.02)
    return max(0, min(0.94, efficiency))

# Modeling the spiking neural capture mechanism
# Using a clean scope to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - ERest) + I_ext) / tau : volt
ERest = -70*mV
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_ext = '15*mV * rand()'
run(50*ms)

# Data generation for concrete performance
voltages = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
data = []
for voltage in voltages:
    eff = simulate_bgl_efficiency(voltage, 0.1)
    data.append([voltage, "Active", "Heavy Metals", eff])

# Print table >= 5 rows using raw python formatting
print(f"{'Voltage_V':<12} | {'Mode':<10} | {'Target':<14} | {'Efficiency':<10}")
print("-" * 52)
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<10} | {row[2]:<14} | {row[3]:<10.4f}")

# Chemical representation of the active interface monomer
smiles = "CC(=O)NCC1C(O)C(O)C(OC1O)CO" 
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nBGL Interface Backbone SMILES: {Chem.MolToSmiles(mol)}")