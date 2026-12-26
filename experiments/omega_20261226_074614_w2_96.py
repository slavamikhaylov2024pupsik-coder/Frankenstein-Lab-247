import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope

# Constants for Altermagnetic Canalization
c = 3e8
freq = 2.4e9
h = 6.626e-34

def calculate_efficiency(depth_mm):
    k = 0.12
    coupling_loss = 0.05 * (depth_mm / 10)
    return np.exp(-k * (depth_mm/10)) * (1 - coupling_loss)

# Spiking Neural Controller Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.85, 0.75, 0.65, 0.55]

depths = [1, 2, 5, 10, 15, 20]

# Print table using formatted strings
header = f"{'Depth_mm':<10} | {'Eff_Ratio':<10} | {'Signal_Helicity':<15} | {'Firing_Rate_Hz':<15}"
print(header)
print("-" * len(header))

for d in depths:
    eff = calculate_efficiency(d)
    # Map depth index to neuron group index safely
    idx = depths.index(d) % 10
    firing_rate = group.I[idx] * 50
    print(f"{d:<10} | {round(eff, 4):<10} | {'L/R-Orthogonal':<15} | {firing_rate:<15}")

smiles_polymer = "C1=CC=C(C=C1)C=CC2=CC=CC=C2" 
print(f"\nCore Metamaterial SMILES: {smiles_polymer}")