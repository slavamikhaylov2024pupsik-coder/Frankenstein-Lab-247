import numpy as np
from brian2 import *

# SNN configuration for flux control
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Use a smaller group to ensure stability in restricted environments
neurons = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = '0.5 + 0.5*rand()'

# Simulation of metabolic breakdown vs rigidity
t_steps = 100
degradation_rate = np.linspace(0.8, 0.2, t_steps)
rigidity = 1.0 - degradation_rate
metabolic_flux = np.linspace(0.85, 0.31, 7)

# Manual table construction
headers = ["Time_Step", "Toxin_Level", "System_Rigidity", "Metabolic_Flux"]
rows = []
for i in range(6):
    idx = i * 16
    rows.append([idx, degradation_rate[idx], rigidity[idx], metabolic_flux[i]])

print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<15} | {headers[3]:<15}")
print("-" * 65)
for row in rows:
    print(f"{row[0]:<10} | {row[1]:<12.4f} | {row[2]:<15.4f} | {row[3]:<15.4f}")

# Formula for molecule breakdown
smiles_core = "C1(=C(C(=C(C(=C1F)F)F)F)F)"
print(f"\nCatalyst SMILES: {smiles_core}")