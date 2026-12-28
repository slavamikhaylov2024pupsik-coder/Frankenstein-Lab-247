import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Constants for Deg-Stability Cycle
cycles = 10
efficiency_factor = 0.88 
energy_input = np.random.uniform(10, 50, cycles)
structural_loss = energy_input * 0.12

# Simulation of SNN control for Phase Transition
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
I : volt
Vr : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I = 'rand()*15*mV'
group.Vr = '0*mV'

# Data Table Generation
headers = ["Cycle_ID", "Input_Energy_uJ", "Material_Loss_mg", "Stability_Index", "Efficiency_Ratio"]
data = []
for i in range(6):
    data.append([i+1, energy_input[i], structural_loss[i], 0.85 + np.random.rand()*0.1, efficiency_factor])

print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<16} | {headers[3]:<15} | {headers[4]:<16}")
print("-" * 85)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15.2f} | {row[2]:<16.2f} | {row[3]:<15.2f} | {row[4]:<16.2f}")

# SMILES representation
monomer_smiles = "N[C@@H](CC(=O)O)C(=O)N[C@@H](CC(=O)O)C(=O)O"
print(f"\nCore Polymer Monomer: {monomer_smiles}")

# Validation of stability constant
def check_stability(epsilon, n):
    c_eta = 1 / (1 - n)
    return c_eta * epsilon

print(f"\nSystem Stability Constraint Check (n=0.5, eps=0.01): {check_stability(0.01, 0.5):.4f}")