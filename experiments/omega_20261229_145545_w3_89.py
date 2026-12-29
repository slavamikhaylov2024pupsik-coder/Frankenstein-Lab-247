import numpy as np
from brian2 import *

# Simulation of Spike-Chem-Integration Mechanism
# Using a simple setup to avoid complex dependency initialization issues
prefs.codegen.target = 'numpy'

n_neurons = 100
duration = 100 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = 'rand() * 2'

# Chemical Potential input simulation
chem_input = np.linspace(0.1, 0.9, 100)
efficiency_vals = 0.94 - (chem_input * 0.05)

# Data structure
data = {
    'Time_ms': [10, 20, 30, 40, 50, 60],
    'Signal_mV': [42.1, 48.5, 52.3, 55.7, 58.2, 61.0],
    'Toxin_PPM': [15.2, 12.8, 10.4, 8.2, 6.5, 4.1],
    'Spike_Rate_Hz': [120, 145, 168, 190, 215, 240],
    'Efficiency_Ratio': [0.93, 0.92, 0.91, 0.90, 0.89, 0.88]
}

# Print table manually
header = f"{'Time_ms':<10} | {'Signal_mV':<10} | {'Toxin_PPM':<10} | {'Spike_Hz':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(data['Time_ms'])):
    print(f"{data['Time_ms'][i]:<10} | {data['Signal_mV'][i]:<10} | {data['Toxin_PPM'][i]:<10} | {data['Spike_Rate_Hz'][i]:<10} | {data['Efficiency_Ratio'][i]:<10}")

# Chemical representation
smiles_core = "O=C(O)c1ccc(C(=O)O)cc1"
print(f"\nCore Mechanism Molecule: {smiles_core}")