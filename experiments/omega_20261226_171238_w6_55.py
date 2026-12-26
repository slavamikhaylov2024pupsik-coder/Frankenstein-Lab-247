import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters
n_neurons = 10
duration = 100 * ms
degradation_rate = 0.02
eff = 0.88 

# Simulation
tau = 20 * ms
eqs = '''
dv/dt = (-(v + 60*mV) + degradation_rate * I_noise) / tau : volt
I_noise : amp
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_noise = 'rand() * 10*nA'
run(duration)

# Data generation
headers = ["Cycle_ID", "Degradation_Index", "Structural_Rigidity", "Conductivity_mS", "Power_Efficiency"]
data = [
    [1, 0.1, 0.95, 12.4, eff * 0.98],
    [2, 0.25, 0.92, 15.6, eff * 0.95],
    [3, 0.42, 0.89, 19.8, eff * 0.92],
    [4, 0.58, 0.84, 24.3, eff * 0.89],
    [5, 0.71, 0.80, 31.0, eff * 0.86],
    [6, 0.85, 0.74, 38.5, eff * 0.82]
]

# Print table
print(f"{headers[0]:<10} {headers[1]:<20} {headers[2]:<20} {headers[3]:<15} {headers[4]:<15}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<20} {row[2]:<20} {row[3]:<15} {row[4]:.4f}")

# SMILES
smiles = "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C.[Cl-].[Zn+2]"
print(f"\nSMILES: {smiles}")