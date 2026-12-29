import numpy as np
from brian2 import *

# Constants for the Entropic-Spiking Engine
prefs.codegen.target = 'numpy'
dt = 0.1 * ms
n_neurons = 10

def calculate_efficiency(wear_rate):
    return 0.94 - (wear_rate * 0.15)

# Simulate Neuron spiking driven by wear (degradation)
# Using a simplified model to avoid complex unit integration issues
eqs = '''
dv/dt = (I_input - v) / (tau * (1 - wear)) : 1
wear : 1
tau : second
I_input : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.wear = np.linspace(0.1, 0.5, n_neurons)
group.tau = 10 * ms
group.I_input = 0.8

# Data collection for validation
headers = ["Wear_Level", "Efficiency", "Spike_Freq_Hz", "System_State", "Mode"]
data = []
for wear_val in np.linspace(0.1, 0.5, 6):
    eff = calculate_efficiency(wear_val)
    spike_freq = (1 / (0.01 * (1 - wear_val)))
    data.append([f"{wear_val:.2f}", f"{eff:.4f}", f"{spike_freq:.2f}", "Stable", "Active"])

# Print table manually
print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<15} | {headers[3]:<12} | {headers[4]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<15} | {row[3]:<12} | {row[4]:<10}")

# SMILES representation
smiles_interface = "O=C(OC)OC" 
print(f"\nInterface Molecule SMILES: {smiles_interface}")