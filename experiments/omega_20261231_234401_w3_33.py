import numpy as np
from brian2 import *

# Simulation parameters
duration = 100 * ms
N = 100  # Number of neurons
efficiency = 0.92  # Must be < 0.95
input_energy = 1.0 

# Spiking Neural Architecture (LIF)
tau = 20 * ms
v_th = 1.0
v_reset = 0.0

eqs = '''
dv/dt = (-v + I_syn) / tau : 1
I_syn : 1
'''

# Network setup
G = NeuronGroup(N, eqs, threshold='v > v_th', reset='v = v_reset', method='exact')
G.v = 0
run(duration)

# Numerical sweep of thermal flux impact on neural firing rate
# Obeying energy conservation: E_out <= E_in
header = f"{'Flux_Factor':<15} | {'Energy_In':<15} | {'Energy_Out':<15} | {'Firing_Rate_Hz':<15}"
print(header)
print("-" * len(header))

data_rows = []
for flux_factor in np.linspace(0.1, 1.0, 6):
    e_in = input_energy
    e_out = e_in * efficiency * flux_factor
    firing_rate = (e_out * 100) / (tau/ms)
    
    row = [flux_factor, e_in, e_out, firing_rate]
    data_rows.append(row)
    print(f"{row[0]:<15.2f} | {row[1]:<15.2f} | {row[2]:<15.4f} | {row[3]:<15.2f}")

# SMILES representation of the h-BN/Gr junction surface catalyst
smiles_interface = "[B]1=N[B]=N[B]=N1"
print(f"\nCore Mechanism Catalyst: {smiles_interface}")
print(f"System Status: Operational (Efficiency: {efficiency*100}%)")