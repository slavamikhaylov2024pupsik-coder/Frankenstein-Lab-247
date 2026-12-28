import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters
n_neurons = 100
tau_mem = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Neuron Model
eqs = '''
dv/dt = (-(v-v_rest) + I_ext) / tau_mem : volt
I_ext : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
group.v = v_rest
group.I_ext = '10*mV * rand()'

# Simulation of degradation cycle (Efficiency < 95%)
steps = 6
headers = ["Cycle", "Integrity", "Energy_Flux", "Efficiency_Percent"]
data = []

for i in range(steps):
    structural_integrity = 1.0 - (i * 0.15)
    efficiency = 0.94 - (i * 0.05) 
    potential = 5.0 * structural_integrity
    data.append([i, round(structural_integrity, 2), round(potential, 2), round(efficiency * 100, 2)])

# Print table
print(f"{headers[0]:<8} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<18}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<12} | {row[3]:<18}")

# RDKit representation of Mitragynine
print("\nSMILES for Dynamic Catalyst: COC1=C(C=CC(=C1)OC)C2CC3CCN(C4C3(C2(C(=O)OC)C=CC4)C)C")