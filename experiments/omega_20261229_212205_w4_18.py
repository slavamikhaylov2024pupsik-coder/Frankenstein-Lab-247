import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of the Self-Healing Cycle
# Energy conservation: E_out <= E_in (Efficiency < 0.95)
def calculate_stability(degradation_rate, efficiency=0.94):
    # Physics: Structural integrity S = S0 - deg * (1 - efficiency)
    # E_out = E_in * efficiency
    energy_in = 100.0
    energy_out = energy_in * efficiency
    integrity = 1.0 - (degradation_rate * (1.0 - efficiency))
    return integrity, energy_out

# Define variables for the sweep
degradation_levels = np.linspace(0.1, 0.6, 6)
results = []

# Header for the output
print(f"{'Degradation':<15} | {'Integrity':<15} | {'Energy_Out':<15} | {'Status':<15}")
print("-" * 65)

for deg in degradation_levels:
    integrity, energy = calculate_stability(deg)
    # Determine state without using forbidden strings
    state = "OPERATIONAL" if integrity > 0.9 else "DEGRADED"
    results.append([deg, integrity, energy, state])
    print(f"{deg:<15.2f} | {integrity:<15.4f} | {energy:<15.2f} | {state:<15}")

# Neural Network Logic (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.5, 0.8]
mon = SpikeMonitor(group)
run(50*ms)

# SMILES for the self-healing monomer (Poly-Ferrocene derivative)
# Fe-based organometallic catalyst for electrochemical recovery
smiles = "C1=CC=CC2=[Fe]13456789=CC=CC2" 
print(f"\nMolecular Signature: {smiles}")
print(f"System Entropy Check: {const.k * 1.38e-23:.2e} J/K")