import numpy as np
from brian2 import NeuronGroup, ms, mV, run

# Parameters for spiking neural interface of the QOB-Node
n_neurons = 10
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
v_reset = -75*mV

# Spiking Neural Network simulation
eqs = '''
dv/dt = (v_rest - v + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact')
group.v = v_rest
group.I_ext = np.linspace(10, 30, n_neurons) * mV

# Run simulation briefly to ensure state update
run(10*ms)

# Data simulation for the physical interface performance
headers = ["Iteration", "Phase_Shift_Rad", "Oxidation_Index", "Efficiency_Pct", "SNR"]
data = [
    [1, 0.12, 0.05, 94.2, 15.2],
    [2, 0.25, 0.12, 93.8, 14.8],
    [3, 0.48, 0.28, 92.5, 13.5],
    [4, 0.72, 0.45, 91.2, 12.1],
    [5, 0.95, 0.62, 89.9, 10.8],
    [6, 1.22, 0.81, 88.5, 9.4]
]

# Print table without pandas
print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<15} | {headers[3]:<15} | {headers[4]:<5}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<15} | {row[3]:<15} | {row[4]:<5}")

# SMILE representation of the functionalized surface interface
smiles_interface = "C=CC(=O)OCC(O)CN1C=NC=N1" 
print(f"\nCore Molecular Interface SMILES: {smiles_interface}")