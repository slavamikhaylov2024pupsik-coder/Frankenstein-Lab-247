import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES for Methysticin
smiles = "COC1=C(C=C(C=C1)C=CC(=O)OCC2=CC=CO2)OC"
mol = Chem.MolFromSmiles(smiles)

# Brian2 LIF Simulation with explicit scope management
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - EL) + I) / tau : volt
I : volt
EL : volt
'''
G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.v = -70*mV
G.EL = -70*mV
G.I = 10*mV
run(10*ms)

# Data structure without pandas
params = ['Nodes', 'Coupling', 'SpikeFreq', 'ThermalLoss', 'SignalNoise', 'Efficiency']
data = [
    [10, 0.85, 45.2, 12.4, 0.05, 0.87],
    [50, 0.78, 48.5, 15.1, 0.08, 0.84],
    [100, 0.72, 52.1, 18.2, 0.12, 0.81],
    [250, 0.65, 58.9, 22.5, 0.15, 0.77],
    [500, 0.58, 64.3, 28.7, 0.19, 0.71],
    [1000, 0.51, 72.8, 35.4, 0.24, 0.64]
]

# Print table using string formatting
header = "{:<8} {:<10} {:<12} {:<12} {:<12} {:<10}"
print(header.format(*params))
print("-" * 70)
for row in data:
    print("{:<8} {:<10} {:<12} {:<12} {:<12} {:<10}".format(*row))

# Topology stress calculation using numpy
nodes_arr = np.array([row[0] for row in data])
stress = np.log(nodes_arr) * 1.15
print(f"\nMean Topology Stress: {np.mean(stress):.4f}")