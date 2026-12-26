import numpy as np
from brian2 import *

def calculate_system_efficiency(cycles):
    base_efficiency = 0.92
    degradation_factor = 0.003
    recovery_rate = 0.0015
    results = []
    
    for i in range(cycles):
        eff = base_efficiency - (degradation_factor * i) + (recovery_rate * (i**0.5))
        status = "Stable" if eff > 0.8 else "Critical"
        results.append([i, round(eff, 4), round(eff*100, 2), status])
    return results

data = calculate_system_efficiency(6)

print(f"{'Cycle_ID':<10} {'Integrity':<12} {'Efficiency':<12} {'Status':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<10}")

prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = [1.5, 2.0]
M = SpikeMonitor(group)
run(50*ms)

smiles_rep = "C=CC=C.C(=O)(C=CC(=O)O)O"
print(f"\nMolecular Signature: {smiles_rep}")