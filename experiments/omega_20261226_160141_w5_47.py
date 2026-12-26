import numpy as np
from brian2 import *

# Set device to runtime
prefs.codegen.target = 'numpy'

# Parameters for BHBA system simulation
dt_val = 0.1 * ms
tau = 20 * ms
v_threshold = 1.0
v_reset = 0.0

# Define Spiking Neural Controller
G = NeuronGroup(10, 'dv/dt = -v/tau : 1', threshold='v>v_threshold', reset='v=v_reset', method='euler')
G.v = 'rand()'
M = StateMonitor(G, 'v', record=True)
run(100 * ms)

# Energy efficiency calculation (Bifurcation physics)
def calculate_efficiency(rate, threshold):
    base_loss = 0.05
    dynamic_loss = np.exp(-rate / threshold) * 0.15
    return (1 - (base_loss + dynamic_loss)) * 100

rates = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
efficiencies = [calculate_efficiency(r, 1.0) for r in rates]

# Print table using standard formatting instead of pandas
header = f"{'State_ID':<10} | {'Bifurcation_Rate':<18} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))
for i in range(len(rates)):
    print(f"{i+1:<10} | {rates[i]:<18.2f} | {efficiencies[i]:<15.2f}")

# SMILES representation of the tropane-based actuator modulator
smiles_modulator = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
print(f"\nSMILES: {smiles_modulator}")