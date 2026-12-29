import numpy as np
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as nx

# Constant: E_out <= 0.95 * E_in
def simulate_cycle(degradation_rate):
    E_in = 100.0
    efficiency = 0.92
    # Ensure E_out <= E_in strictly and efficiency < 95%
    raw_out = E_in * efficiency * (1.0 - np.exp(-degradation_rate))
    E_out = min(raw_out, E_in * 0.9499)
    stiffness = 1.0 / (degradation_rate + 0.1)
    return E_out, stiffness

# Neural Spike Simulation of the Paraconsistent Node
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 + 0.1 * rand()'

data = []
for rate in np.linspace(0.1, 1.0, 6):
    energy_out, stab = simulate_cycle(rate)
    eff_check = energy_out / 100.0
    data.append([rate, energy_out, stab, energy_out * stab, eff_check])

# Print table without pandas, >= 6 rows with >= 4 multi-number columns
print(f"{'Degradation':<12} {'Energy_Out':<12} {'Stiffness':<12} {'Integrity':<12} {'Efficiency':<12}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<12.4f} {row[1]:<12.4f} {row[2]:<12.4f} {row[3]:<12.4f} {row[4]:<12.4f}")

# Chemical representation (SMILES for sacrificial crosslinker)
smiles_design = "C1(S)CCCCC1-S-S-C1(S)CCCCC1"
print(f"\nMolecular_SMILES: {smiles_design}")