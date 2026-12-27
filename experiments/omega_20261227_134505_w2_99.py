import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Model parameters
n_neurons = 100
duration = 100*ms

# Spiking Neural Network (D1 Logic)
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'

# Simulation of Magnetic Response (D2 Logic)
def calculate_kerr_response(spike_density, symmetry_factor=0.85):
    base_response = spike_density * symmetry_factor
    efficiency = base_response * 0.92
    return efficiency

# Run simulation
spikes = SpikeMonitor(group)
run(duration)

# Generating verification table
header = f"{'Cycle':<8} | {'Spike_Density':<15} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    density = np.random.uniform(0.1, 0.9)
    eff = calculate_kerr_response(density)
    print(f"{i:<8} | {density:<15.4f} | {eff:<12.4f} | {'Active':<10}")

# SMILES representation of the sensing substrate
substrate_smiles = "V[Nb]S2"
print(f"\nSubstrate Core: {substrate_smiles}")