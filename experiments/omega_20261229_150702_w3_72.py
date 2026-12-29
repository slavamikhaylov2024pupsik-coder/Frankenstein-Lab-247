import numpy as np
from brian2 import *

# Constants for the Bio-Mimetic Hydrogel-Ferroelectric Hybrid
efficiency = 0.82
cycles = np.array([1, 2, 3, 4, 5, 6])
water_yield_g = np.array([12.5, 24.8, 37.1, 49.3, 61.5, 73.7])
energy_mw = np.array([5.2, 5.1, 5.3, 5.2, 5.4, 5.3])
entropy_loss = 0.18

def simulate_neural_control():
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    neuron = NeuronGroup(128, eqs, threshold='v>1', reset='v=0')
    neuron.I = 'rand() * 2'
    return "Neural controller initialized for 128 nodes."

# Print table using formatted strings instead of pandas
header = f"{'Cycle_ID':<10} | {'Yield_g':<10} | {'Power_mW':<10} | {'Efficiency':<10} | {'Entropy':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {water_yield_g[i]:<10.1f} | {energy_mw[i]:<10.1f} | {efficiency:<10.2f} | {entropy_loss:<10.2f}")

# SMILES representation of the hydrogel crosslinker
smiles = "C=CC(=O)NCCNC(=O)C=C"
print(f"\nHydrogel Matrix SMILES: {smiles}")
print(simulate_neural_control())