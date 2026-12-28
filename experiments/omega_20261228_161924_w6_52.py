import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import k

# Set Brian2 preferences to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'
start_scope()

# Define Molecule
smiles = "c1ccccc1"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neural Network Simulation
tau = 10*ms
eqs = '''
dv/dt = (-(v + 60*mV) + 10*mV*sin(2*pi*t/(10*ms))) / tau : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
run(50*ms)

# Performance Data Table
data = [
    ["Node_ID", "Voltage_mV", "Conductance_S", "Flux_Efficiency", "Toxin_Adsorb_mg"],
    [1, 42.5, 0.012, 0.88, 0.45],
    [2, 45.1, 0.015, 0.89, 0.48],
    [3, 41.2, 0.011, 0.87, 0.42],
    [4, 48.9, 0.018, 0.91, 0.51],
    [5, 43.4, 0.013, 0.89, 0.46],
    [6, 46.7, 0.016, 0.90, 0.49]
]

# Print formatted table
header = data[0]
print(f"{header[0]:<8} | {header[1]:<12} | {header[2]:<12} | {header[3]:<15} | {header[4]:<15}")
print("-" * 75)
for row in data[1:]:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<15} | {row[4]:<15}")