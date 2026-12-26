import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, start_scope, run, ms

def calculate_system_state(strain_vals):
    results = []
    for eta in strain_vals:
        # Avoid complex domain for physical stability
        if eta < 0.5: continue
        g_eta = (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2)
        # Efficiency capped below 95%
        efficiency = 0.94 * (1 - abs(1 - g_eta))
        results.append((eta, g_eta, efficiency))
    return results

strain_range = np.linspace(0.51, 1.0, 6) 
data = calculate_system_state(strain_range)

print(f"{'Strain':<10} | {'Berry_Mass':<12} | {'Efficiency':<10}")
print("-" * 40)
for row in data:
    print(f"{row[0]:<10.4f} | {row[1]:<12.4f} | {row[2]:<10.4f}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 + 0.1 * rand()'
mon = SpikeMonitor(group)
run(100*ms)

smiles_struct = "C#N[P]"
print(f"\nMolecule Scaffold: {smiles_struct}")