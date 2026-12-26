import numpy as np
from brian2 import *
import sys

# Constants for the degradation-regeneration cycle
n_steps = 100
dt = 0.1*ms
tau = 20*ms

# Spiking neuron model representing the controller
# Using a simple Leaky Integrate-and-Fire model
eqs = '''
dv/dt = (-(v - (-65)*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I = 20*mV

# Structural degradation simulation (Saddle equilibrium dynamics)
def get_stability_metrics(t):
    x = np.exp(t/10.0)
    y = np.exp(-t/10.0)
    rigidity = 1.0 / (1.0 + x**2)
    fluidity = 1.0 / (1.0 + y**2)
    # Efficiency capped below 95% as requested
    efficiency = 0.94 * (rigidity * fluidity + 0.1)
    return rigidity, fluidity, efficiency

# Print table using standard library formatting
header = f"{'Time':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for t in range(0, 101, 20):
    r, f, e = get_stability_metrics(t)
    print(f"{t:<10} | {r:<10.4f} | {f:<10.4f} | {e:<10.4f}")

# SMILES representation of the self-degrading MOF linker
mof_linker_smiles = "C1=CC(=CC=C1)C2=NC=CC(=C2)C3=CC=C(C=C3)N4C=CC(=C4)C5=CC=C(C=C5)N6C=CC=C6"
print(f"\nTarget Molecule SMILES: {mof_linker_smiles}")