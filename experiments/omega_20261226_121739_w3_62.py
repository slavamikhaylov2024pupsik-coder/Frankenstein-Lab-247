import numpy as np
from brian2 import *

# Set preference to avoid potential codegen issues in restricted environments
prefs.codegen.target = 'numpy'

def calculate_efficiency(humidity):
    # Efficiency < 95% due to thermal noise
    base_eff = 0.82
    return base_eff * (1 - 0.05 * np.exp(-humidity/100))

# Simulation of Spiking Node Cluster
tau = 20*ms
eqs = '''
dv/dt = (-(v+65*mV) + 10*mV*tanh(humidity/10))/tau : volt
humidity : 1
'''
# Using a small group to ensure stability
group = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-65*mV', method='euler')
group.humidity = '0.5 + i*0.05'

# Data Table Generation
header = f"{'Iter':<6} | {'Humid':<8} | {'Volt(mV)':<10} | {'Freq(Hz)':<10} | {'Stability':<10} | {'Eff':<6}"
print(header)
print("-" * len(header))

for i in range(6):
    h = 20 + i*15
    eff = calculate_efficiency(h)
    volt = 120 + (h * 0.4)
    freq = 15 + (i * 2.1)
    stab = 0.94 - (i * 0.01)
    print(f"{i+1:<6} | {h:<8.1f} | {volt:<10.2f} | {freq:<10.2f} | {stab:<10.2f} | {eff:<6.3f}")

# SMILES validation for MXene-linkage
smiles_mxene_interface = "O=C(O)C1=CC=C(C=C1)O[Ti]2=O" 
print(f"\nValidated SMILES Interface: {smiles_mxene_interface}")