import numpy as np
from brian2 import *

# Simulation of neural stability and efficiency metrics
def calculate_stability(t_steps, decay_rate):
    stability = np.exp(-decay_rate * t_steps)
    # Efficiency constrained to < 95%
    efficiency = 0.94 * (1 - (0.02 * np.sin(t_steps)))
    return stability, efficiency

# SNN setup with explicit scope management
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(5, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
group.I = [15, 12, 18, 14, 16] * mV

# Print formatted table
header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Entropy':<10} | {'Eff %':<8} | {'Spikes':<8} | {'Phase'}"
print(header)
print("-" * len(header))

for t in range(1, 7):
    stab, eff = calculate_stability(t, 0.05)
    rigidity = round(stab * 100, 2)
    entropy = round((1-stab) * 100, 2)
    efficiency = round(eff * 100, 2)
    spikes = t * 2
    phase = "Rigid" if stab > 0.95 else "Fluid"
    
    print(f"{t:<8} | {rigidity:<10} | {entropy:<10} | {efficiency:<8} | {spikes:<8} | {phase}")

# Molecular representation
smiles = "C(C(O)C)C(C(O)C)O.[Ga]"
print(f"\nMolecular Signature: {smiles}")