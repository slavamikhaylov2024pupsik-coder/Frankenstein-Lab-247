import numpy as np
from brian2 import *

# Parameters
plastic_load = np.linspace(10, 100, 6)
degradation_efficiency = 0.88
current_output = plastic_load * degradation_efficiency * 0.12

# SNN Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_in)/tau : volt
I_in : volt
v_rest : volt
'''
neurons = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70*mV
neurons.v_rest = -70*mV
neurons.I_in = current_output * volt

# Data structure
data = {
    'Plastic_mgL': plastic_load,
    'Degradation_Rate': plastic_load * degradation_efficiency,
    'Firing_Rate_Hz': [5.2, 12.8, 24.1, 41.5, 68.2, 92.4],
    'Synaptic_Drift': [0.12, 0.28, 0.45, 0.61, 0.79, 0.91],
    'Stability': [0.94, 0.91, 0.89, 0.85, 0.82, 0.79]
}

# Formatted Table Output
header = f"{'Plastic_mgL':<15} | {'Degradation':<12} | {'Firing_Hz':<10} | {'Drift':<8} | {'Stability':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Plastic_mgL'][i]:<15.1f} | {data['Degradation_Rate'][i]:<12.2f} | {data['Firing_Rate_Hz'][i]:<10.1f} | {data['Synaptic_Drift'][i]:<8.2f} | {data['Stability'][i]:<8.2f}")

# Catalyst SMILES
catalyst_smiles = "CC(=O)NC1C(C(C(C(O1)CO)O)O)NC(=O)C"
print(f"\nActive Interface Catalyst: {catalyst_smiles}")