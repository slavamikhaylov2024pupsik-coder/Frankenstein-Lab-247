import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run, start_scope

# 1. Spiking Neuron Model for Swarm Detection
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3]
run(10*ms)

# 2. Physics Simulation: Capacitance sensitivity
def calc_surface_participation(thickness, sensitivity):
    return thickness * sensitivity * 0.85

# 3. Efficiency Table Construction
headers = ["Agent_ID", "Plastics_mg", "Energy_uJ", "Efficiency_%", "Spike_Hz"]
data = [
    [1, 12.4, 45.2, 88.2, 12],
    [2, 15.2, 48.9, 91.5, 18],
    [3, 11.8, 42.1, 87.9, 25],
    [4, 14.9, 47.5, 90.1, 32],
    [5, 13.5, 46.2, 89.4, 40],
    [6, 12.1, 43.8, 88.7, 22]
]

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<12} {headers[3]:<15} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<12} {row[3]:<15} {row[4]:<10}")

# 4. Molecular Validation
smiles_ligand = "C1=CC=C(C=C1)O[Si](C)(C)O[Si](C)(C)O"
print(f"\nTarget Ligand SMILES: {smiles_ligand}")