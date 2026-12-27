import numpy as np
from brian2 import *

def simulate_sensor_efficiency(n_particles, bias_voltage):
    # Efficiency capped at < 95%
    efficiency = 0.94 * (1 - np.exp(-0.01 * n_particles)) * (1 - 0.05 * bias_voltage)
    return efficiency

# Initialize SNN with explicit namespace to avoid import conflicts
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*2'

# Data generation
data = []
for i in range(1, 7):
    particles = i * 100
    eff = simulate_sensor_efficiency(particles, 0.5)
    data.append([i, particles, round(eff, 4), "Active"])

# Print table
header = f"{'Cycle':<8} | {'Particles':<12} | {'Efficiency':<12} | {'Status':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<8}")

# Chemical structure placeholder
smiles_motif = "FC(F)(C(F)(F)C(=O)O)F"
print(f"\nCore Catalyst SMILES: {smiles_motif}")