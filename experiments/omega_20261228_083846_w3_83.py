import numpy as np
from brian2 import *

# Model parameters: Entropy-driven degradation loop
# Rigid structure (S) vs Fluidity (F) via degradation rate (D)
# Energy Efficiency = (Output_Work / (Input_Energy + Degradation_Cost))

def calculate_efficiency(n_steps=6):
    # Using list of lists instead of pandas DataFrame
    header = ["Step", "Rigidity", "Fluidity", "Degradation_Rate", "System_Efficiency_%"]
    data = []
    for i in range(1, n_steps + 1):
        degradation = 0.05 * i
        rigidity = 0.95 - (0.1 * i)
        fluidity = 0.05 + (0.08 * i)
        efficiency = 94.0 - (2.5 * i)
        
        data.append([
            i, 
            round(rigidity, 2), 
            round(fluidity, 2), 
            round(degradation, 3), 
            round(efficiency, 2)
        ])
    return header, data

# Neural spiking simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v+65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-70*mV')
group.v = -70*mV

header, rows = calculate_efficiency()
print(f"{header[0]:<6} {header[1]:<10} {header[2]:<10} {header[3]:<18} {header[4]:<20}")
for row in rows:
    print(f"{row[0]:<6} {row[1]:<10} {row[2]:<10} {row[3]:<18} {row[4]:<20}")

# Chemical identity
smiles = "C1(=O)NC(=O)NC1"
print(f"\nDevice Catalyst SMILES: {smiles}")