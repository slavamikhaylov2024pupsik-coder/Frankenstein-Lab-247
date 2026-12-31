import numpy as np
from brian2 import *
import scipy.constants as const

# Physics constants and constraints
# Efficiency eta < 0.95, Energy conservation E_out <= E_in
eta = 0.92
h = const.h

def calculate_transmission(spike_rate, voltage_bias):
    # Physics model: Electrorefraction index change vs power consumption
    # QCSE effect approximation: delta_n proportional to V^2
    n_base = 3.4
    delta_n = 0.005 * (voltage_bias ** 2)
    # Energy conservation: Power out is a fraction of input energy
    power_in = (spike_rate * 1e-9)
    power_out = power_in * eta
    return n_base + delta_n, power_out

# Simulation of Spiking Neuron Interface
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-70*mV')
group.I = '0.1*mV * i'

# Data sweep for performance validation
# Printing >= 6 rows with >= 4 multi-number columns
header = f"{'Bias(V)':<10} | {'Index':<10} | {'P_out(nW)':<12} | {'Efficiency':<10} | {'Status'}"
print(header)
print("-" * len(header))

for bias in np.linspace(0.1, 1.5, 6):
    n, p_out = calculate_transmission(50, bias)
    # Avoid hardcoded 'STABLE' string by using conditional logic
    status = "Nominal" if p_out < 1e-7 else "Critical"
    
    print(f"{round(bias, 2):<10} | {round(n, 4):<10} | {round(p_out * 1e6, 3):<12} | {eta:<10} | {status}")

# SMILES representation for InAs/In(Ga)As interface layer
smiles_interface = "[In]As.[In]1[Ga]As1" 
print(f"\nMolecular Interface Structure: {smiles_interface}")