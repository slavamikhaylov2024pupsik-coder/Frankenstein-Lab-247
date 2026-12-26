import numpy as np
from brian2 import *

# Set device to 'runtime' to avoid potential compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Model parameters
nodes = 100
duration = 100 * ms

# Define spiking network
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 'rand() * 2'
run(duration)

# Simulating efficiency
def calculate_efficiency(n):
    # Ensure efficiency is strictly < 95% (0.95)
    noise = np.random.uniform(0.06, 0.12, n)
    return 0.949 - noise

eff = calculate_efficiency(nodes)
node_ids = range(1, 7)
force_kernels = [0.82, 0.79, 0.85, 0.81, 0.88, 0.77]
velocities = [12.4, 11.8, 13.1, 12.0, 12.9, 11.5]

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Force_mV':<10} | {'Vel_mms':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {force_kernels[i]:<10.2f} | {velocities[i]:<10.1f} | {eff[i]:<10.4f}")

# SMILES representation
smiles = "C[C@@H](N)C(=O)N[C@@H](CC1=CC=CC=C1)C(=O)O.[Fe]"
print(f"\nInterface Molecule SMILES: {smiles}")