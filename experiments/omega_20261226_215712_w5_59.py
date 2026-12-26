import numpy as np
from brian2 import *

# Simulation of the spiking control for the rigid/fluid phase transition
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = '0.9'

# Calculate cycle efficiency (eta = 1 - T_low/T_high)
def calculate_efficiency(t_low, t_high):
    return (1 - (t_low / t_high)) * 0.92

data = []
for i in range(1, 7):
    t_h = 300 + (i * 50)
    eff = calculate_efficiency(293, t_h)
    data.append([i, t_h, 293, round(eff, 4)])

# Print table without pandas
header = f"{'Cycle_ID':<10} | {'T_High_K':<10} | {'T_Low_K':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# SMILES representation of the self-healing hydrogel scaffold
smiles_hydrogel = "CC(C(=O)NCCS)CC(C(=O)O)CC(C(=O)N)C"
print(f"\nMolecular Scaffold SMILES: {smiles_hydrogel}")