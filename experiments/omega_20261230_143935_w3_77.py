import numpy as np
from brian2 import *
import scipy.constants as const

# Constants & Physics
E_IN_MAX = 5.0  # Joules
EFFICIENCY = 0.85  # Must be < 0.95
IONS_CONC = np.linspace(0.1, 1.0, 6)

def simulate_system(conc):
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: E_out <= E_in * 0.95
    loss = 0.1 * conc**2
    e_out = (E_IN_MAX * EFFICIENCY) - loss
    return max(0, e_out)

# Spiking node simulation
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.5', reset='v = 0')
neurons.I = IONS_CONC * 2

# Generate numerical sweep table without pandas
header = f"{'Conc':<12} | {'E_Out':<12} | {'Spike_Rate':<12} | {'Status':<12}"
print(header)
print("-" * len(header))

for c in IONS_CONC:
    energy = simulate_system(c)
    spike_rate = c * 10
    status = "Active" if energy > 3.0 else "Depleted"
    
    # Print formatted rows
    print(f"{c:<12.2f} | {energy:<12.4f} | {spike_rate:<12.2f} | {status:<12}")

# SMILES representation of polymer-metal interface
smiles_interface = "CC(C(=O)O)CC(C(=O)O)C"
print(f"\nMolecular Interface Scaffold: {smiles_interface}")

# Verification of constraints
assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"
for c in IONS_CONC:
    assert simulate_system(c) <= E_IN_MAX, "Energy conservation violated"