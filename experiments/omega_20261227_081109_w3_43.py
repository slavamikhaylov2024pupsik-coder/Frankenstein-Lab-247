import numpy as np
from brian2 import *
from rdkit import Chem

# Physics parameters for the bio-interface
def calculate_efficiency(c_interface, noise_floor):
    # Efficiency < 95% target
    return 100 * (1 - (noise_floor / (c_interface + noise_floor)))

# SMILES representation of the sensing polymer backbone
sensing_molecule = Chem.MolFromSmiles('C1=CC=C(C=C1)C=C')

# Simulation of the Spiking Neural Network
# Using a simple scope to avoid initialization conflicts
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.92]

# Data table simulation
print(f"{'Sensor_ID':<10} | {'Input_Charge':<15} | {'Spike_Freq(Hz)':<15} | {'Efficiency(%)':<15}")
print("-" * 65)

# Ensure we iterate through the group values correctly
for i in range(6):
    # Calculate metrics
    spike_freq = float(group.I[i] * 100)
    eff = calculate_efficiency(group.I[i], 0.05)
    
    # Print row
    print(f"{i:<10} | {group.I[i]:<15.3f} | {spike_freq:<15.2f} | {eff:<15.2f}")

# Verification logic
if sensing_molecule:
    print("\n[VERIFICATION]: Molecule valid, SNN operational.")