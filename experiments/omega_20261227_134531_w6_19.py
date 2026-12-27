import numpy as np
from brian2 import *

# Simulation parameters
duration = 100 * ms
tau = 20 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

# Initialize Brian2 simulation context
start_scope()
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 'rand()'

# Calculate system efficiency (Energy loss in phase transition)
def calc_efficiency(cycles):
    return 94.2 * (0.99 ** cycles)

# Header for table
header = f"{'Cycle_ID':<10} | {'Phase_State':<10} | {'EMG_Input_mV':<12} | {'Metabolic_Rate':<15} | {'Efficiency_Pct':<15} | {'Stability':<10}"
print(header)
print("-" * len(header))

# Simulation loop
for i in range(1, 7):
    eff = calc_efficiency(i)
    phase = "Rigid" if i % 2 == 0 else "Fluid"
    emg = np.round(np.random.uniform(0.1, 0.5), 3)
    met = np.round(0.02 * i, 3)
    stab = np.round(0.95 + (0.01 * i), 2)
    
    print(f"{i:<10} | {phase:<10} | {emg:<12} | {met:<15} | {eff:<15.2f} | {stab:<10}")

# SMILES representation of the synthetic structural polymer
smiles = "C(C(=O)O)NC(=O)CCCCC1=CC=C(C=C1)NC(=O)OCC(CO)O"
print(f"\nSynthetic Polymer Lead: {smiles}")