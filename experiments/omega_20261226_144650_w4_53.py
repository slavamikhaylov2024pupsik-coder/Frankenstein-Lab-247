import numpy as np
from rdkit import Chem
from brian2 import *

smiles_aps = "CC(CC1=CC=CC=C1)CC(CC2=CC=CC=C2)O"
mol = Chem.MolFromSmiles(smiles_aps)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.9, 0.7]
M = StateMonitor(group, 'v', record=True)
run(100*ms)

def calculate_cycle_efficiency(deg_rate, bind_rate):
    val = (bind_rate / (deg_rate + 0.1)) * 0.92
    return min(val, 0.94)

cycles = np.arange(1, 7)
degradation = [0.12, 0.15, 0.18, 0.22, 0.25, 0.30]
binding = [0.11, 0.14, 0.17, 0.20, 0.23, 0.27]
efficiency = [calculate_cycle_efficiency(d, b) for d, b in zip(degradation, binding)]
phase_state = ["Rigid", "Rigid", "Fluid", "Fluid", "Rigid", "Rigid"]

print(f"{'Cycle':<8} | {'Deg_Rate':<10} | {'Bind_Cap':<10} | {'Efficiency':<10} | {'Phase':<8}")
print("-" * 60)

for c, d, b, e, p in zip(cycles, degradation, binding, efficiency, phase_state):
    print(f"{c:<8} | {d:<10.2f} | {b:<10.2f} | {e:<10.4f} | {p:<8}")