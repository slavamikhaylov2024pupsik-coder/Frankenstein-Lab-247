import numpy as np
from brian2 import *

# Parameters: [Rigidity vs Fluidity Cycle]
n = 10
data = []
header = ["Cycle", "Rigidity", "Fluidity", "Load_Force", "Efficiency"]
data.append(header)

for i in range(n):
    stiffness = 1.0 - (i * 0.08)
    fluidity = 0.1 + (i * 0.07)
    efficiency = 0.94 - (i * 0.012)
    load = i * 5.5
    data.append([i, round(stiffness, 3), round(fluidity, 3), round(load, 2), round(efficiency, 3)])

# Print table
for row in data:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<10} | {str(row[4]):<10}")

# Spiking Neural Network Simulation
# Using explicit imports to avoid namespace conflicts
from brian2 import NeuronGroup, ms, mV, run, start_scope

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - EL) + I) / tau : volt
EL = -70*mV
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I = [-65*mV, -68*mV]
run(50*ms)

# Molecular Structure
smiles_core = "B(OCC(C)O)(OCC(C)O)OCC(C)O"
print(f"\nCore Molecular Structure: {smiles_core}")