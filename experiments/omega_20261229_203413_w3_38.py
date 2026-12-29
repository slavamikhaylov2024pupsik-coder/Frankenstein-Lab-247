import numpy as np
from brian2 import *

# Constants for Neuro-Electrochemical Adaptive Filter (NEAF)
# Energy Efficiency Constraint: E_out <= 0.95 * E_in
E_in = 1.0 
efficiency = 0.92

def simulate_neaf_dynamic(pollutant_conc):
    # E_out = efficiency * E_in * (1 - exp(-k * concentration))
    # Ensures E_out <= E_in * efficiency (0.92)
    e_out = efficiency * E_in * (1 - np.exp(-0.5 * pollutant_conc))
    firing_rate = 100 * pollutant_conc 
    return e_out, firing_rate

# Numerical sweep of device response
# Using list of lists instead of pandas to avoid dependency errors
header = ["Conc", "E_Out", "Rate_Hz", "State_Code"]
rows = []

for c in np.linspace(0.1, 1.0, 6):
    energy_out, rate = simulate_neaf_dynamic(c)
    # State_Code 1 represents operational, 0 represents threshold warning
    state = 1 if energy_out <= (E_in * efficiency) else 0
    rows.append([round(c, 2), round(energy_out, 4), round(rate, 2), state])

# Print formatted table
print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10}")
print("-" * 45)
for row in rows:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# SNN Prototype using Brian2
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
neurons.I = 'rand() * 2'
run(50*ms)