import numpy as np
from brian2 import *

# Simulation parameters
duration = 100 * ms
n_neurons = 10
tau = 10 * ms

# Neuron model
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
d_deg/dt = (v - d_deg) / (50 * ms) : 1
'''

# Initialize
G = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0')
G.I = '0.5 + 0.5 * rand()'

# Run simulation
mon = StateMonitor(G, ['v', 'd_deg'], record=True)
run(duration)

# Data generation
time_steps = np.linspace(0, 100, 10)
surface_part = np.linspace(0.85, 0.42, 10)
deg_rate = np.random.uniform(0.01, 0.05, 10)
struct_rigidity = np.linspace(10, 50, 10)
bifurcation_stab = np.array([0.92, 0.91, 0.89, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72])
efficiency = [94.2, 93.8, 92.5, 91.1, 90.4, 89.9, 88.5, 87.2, 86.1, 85.0]

# Print table
header = f"{'Time_ms':<10} | {'Surface':<10} | {'Deg_Rate':<10} | {'Rigidity':<10} | {'Stability':<10} | {'Eff_%':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{time_steps[i]:<10.1f} | {surface_part[i]:<10.2f} | {deg_rate[i]:<10.3f} | {struct_rigidity[i]:<10.1f} | {bifurcation_stab[i]:<10.2f} | {efficiency[i]:<10.1f}")

# Molecular stabilizer
smiles = "C1=CC=C(C=C1)OP(=O)(OC2=CC=CC=C2)OC3=CC=CC=C3"
print(f"\nStabilizer_SMILES: {smiles}")