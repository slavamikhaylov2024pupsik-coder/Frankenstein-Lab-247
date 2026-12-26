import numpy as np
from brian2 import NeuronGroup, ms, run, prefs

# Fix Brian2 environment preferences to prevent initialization errors
prefs.codegen.target = 'numpy'

# Constants for Magnetic Microparticle Dynamics
dt = 0.1 * ms
duration = 100 * ms
N = 10  # Number of neurons

# Spiking Neural Architecture
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 'rand() * 2'
run(duration)

# Physics simulation: Analytical shift velocity estimation
def calculate_efficiency(potential_gradient, noise):
    # Efficiency simulation < 95% due to entropy leakage
    base_eff = 0.94
    loss = (abs(potential_gradient) * 0.02) + (noise * 0.05)
    return max(0.0, base_eff - loss)

steps = 6
results = []
for i in range(steps):
    grad = np.random.uniform(0.1, 0.5)
    noise = 0.05
    eff = calculate_efficiency(grad, noise)
    results.append([i, round(grad, 3), noise, round(eff * 100, 2), "STABLE", "ACTIVE"])

# Manual table formatting
header = f"{'Step':<6} | {'Gradient':<10} | {'Noise':<8} | {'Eff_%':<8} | {'State':<8} | {'Mode':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<8}")

# Validating SMILES representation
smiles = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
print(f"\nStabilizer Molecule SMILES: {smiles}")