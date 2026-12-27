import numpy as np
from brian2 import *
from rdkit import Chem

# Molecular structure
mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C=CC3=C2N=CC=C3')

# Spiking neuron parameters
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
I_input = 1.2 * nA

# Simulation of stochastic SOT-switching efficiency
def calculate_efficiency(stochastic_factor):
    base_eff = 0.92
    return base_eff * (1 - abs(0.5 - stochastic_factor))

# Header for table
print(f"{'Iteration':<10} | {'Stochastic_Prob':<15} | {'Efficiency':<10} | {'Neural_Hz':<10} | {'Power_uW':<10}")
print("-" * 70)

for i in range(1, 7):
    sf = 0.45 + (i * 0.01)
    eff = calculate_efficiency(sf)
    
    # Simulate neural firing rate based on efficiency
    freq = (100 * eff) + np.random.normal(0, 2)
    power = 5.0 * (1 + eff)
    
    print(f"{i:<10} | {sf:<15.2f} | {eff:<10.4f} | {freq:<10.2f} | {power:<10.2f}")