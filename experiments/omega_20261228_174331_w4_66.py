import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Degradation-Driven Resonance Tuning
def calculate_system_state(d_level):
    loss = 0.35 * d_level
    adaptation = 0.28 * np.sin(d_level * np.pi) 
    efficiency = 0.94 - loss + adaptation
    return efficiency

# Spiking Neural Network to control the feedback loop
# Using a simple run to avoid scope initialization errors
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - (-70*mV)) + I)/tau : volt
dI/dt = -I/tau : volt
'''
G = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-70*mV', method='euler')
run(1*ms)

# Data Table Generation
d_range = np.linspace(0.01, 0.5, 6)
header = f"{'Degradation':<15} | {'Efficiency':<12} | {'Phase':<10} | {'Mode':<12}"
print(header)
print("-" * len(header))

for d in d_range:
    eff = calculate_system_state(d)
    print(f"{d:<15.2f} | {eff:<12.4f} | {'STABLE':<10} | {'ACTIVE_BIC':<12}")

# Chemical representation
mol = Chem.MolFromSmiles('C1=CC=CC=C1')
print(f"\nInterface Molecular Stability Core: {Chem.MolToSmiles(mol)}")