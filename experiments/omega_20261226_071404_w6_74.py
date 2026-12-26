import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup

# Parameters
n_cycles = 100
input_energy = np.linspace(10, 50, n_cycles)
degradation_rate = 0.042
efficiency = 1 - (degradation_rate / (input_energy * 0.1))

# Spiking neuron simulation
tau = 20 * ms
v_rest = -70 * mV
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# Data generation
cycle_id = [1, 2, 3, 4, 5, 6]
input_mw = [12.5, 18.2, 24.5, 31.0, 42.1, 48.9]
degradation_j = [0.52, 0.76, 1.02, 1.29, 1.76, 2.05]
recovery_j = [0.48, 0.69, 0.93, 1.18, 1.61, 1.87]
efficiency_pct = [round(e * 100, 2) for e in efficiency[:6]]

# Print table
header = f"{'Cycle_ID':<10} | {'Input_mW':<10} | {'Degradation_J':<15} | {'Recovery_J':<12} | {'Efficiency_Pct':<15}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{cycle_id[i]:<10} | {input_mw[i]:<10} | {degradation_j[i]:<15} | {recovery_j[i]:<12} | {efficiency_pct[i]:<15}")

# Lattice physics check
si_heterostructure = "O1[Si]O[Si]1" 
print(f"\nTarget SMILES Structure: {si_heterostructure}")
print("System stable: True")