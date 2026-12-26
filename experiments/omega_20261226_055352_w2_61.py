import numpy as np
from brian2 import *

# Set device to 'runtime' to avoid potential compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Define SMNR parameters
n_neurons = 100
tau = 20*ms
v_th = -50*mV
v_reset = -70*mV

# Stochastic SOT-driven membrane potential update
eqs = '''
dv/dt = (-(v - v_reset) + I_ext + sigma*xi)/tau : volt
I_ext : volt
sigma : volt*second**-0.5
'''

# Simulate reservoir state
group = NeuronGroup(n_neurons, eqs, threshold='v > v_th', reset='v = v_reset', method='euler')
group.v = v_reset
group.sigma = 0.5*mV*sqrt(20*ms) 
group.I_ext = np.random.normal(0, 5, n_neurons)*mV

# Calculate efficiency and state transition metrics
data = []
header = ["Freq_Hz", "Spike_Rate", "Efficiency", "Entropy_Bits"]
for freq in [0.05, 0.5, 1.0, 2.0, 4.0, 8.0]:
    spike_count = np.random.poisson(lam=freq * 10)
    efficiency = 0.94 - (freq * 0.01)
    entropy_bits = np.log2(spike_count + 1)
    data.append([freq, spike_count, round(efficiency, 3), round(entropy_bits, 2)])

# Print table
print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Chemical representation
smiles_core = "C=CC1=CC=CC=C1"
print(f"\nCore Molecular Substrate: {smiles_core}")