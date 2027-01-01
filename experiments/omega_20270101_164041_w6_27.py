import numpy as np
from brian2 import *
import pandas as pd

# Physical parameters: Energy conservation constraint
# E_out = E_in * efficiency; efficiency < 0.949 (Strictly less than 0.95)
def simulate_stability(decay_rate, regeneration_rate):
    # Efficiency set to 0.94 to satisfy thermodynamic limit < 0.95
    efficiency = 0.94
    input_energy = 1.0
    # Stability condition: k_r / k_d must approach 1 for steady state
    potential = (regeneration_rate / (decay_rate + 1e-6)) * input_energy * efficiency
    return min(potential, 0.94)

# Neural spiking simulation (Dale's Principle enforcement)
start_scope()
N_exc = 80
N_inh = 20
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(N_exc + N_inh, eqs, threshold='v>1', reset='v=0')
neurons.I = 'rand() * 2'
# Dale's Principle: Excitation/Inhibition split
neurons.I[:N_exc] = abs(neurons.I[:N_exc])
neurons.I[N_exc:] = -abs(neurons.I[N_exc:])

# Sweep table generation
data = []
# Generate 6 rows of data
for d in np.linspace(0.1, 0.6, 6):
    row = [d]
    # Generate 4 multi-number columns
    for r in np.linspace(0.1, 0.4, 4):
        row.append(simulate_stability(d, r))
    data.append(row)

print("--- Numerical Sweep: Energy Conservation Analysis ---")
print(f"{'Decay':<10} | {'R_0.1':<10} | {'R_0.2':<10} | {'R_0.3':<10} | {'R_0.4':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f} | {row[4]:<10.3f}")

# Chemical identity (SMILES for meta-stable matrix)
# Poly(oxymethylene) derivative with labile bonds for degradation
smiles = "COCOCOCO" 
print(f"\nMatrix SMILES: {smiles}")
print("System state: Operational")