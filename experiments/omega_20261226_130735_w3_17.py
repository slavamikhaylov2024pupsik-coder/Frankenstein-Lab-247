import numpy as np
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Disable Brian2's aggressive code generation to prevent import/compilation errors in restricted environments
prefs.codegen.target = 'numpy'

def calculate_lattice_stability(substituent_atomic_number):
    base_stability = 0.98
    penalty = abs(substituent_atomic_number - 26) * 0.012
    return max(0.60, base_stability - penalty)

elements = ['Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn']
header = f"{'Element':<10} | {'Atomic_N':<10} | {'Stability':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i, el in enumerate(elements):
    stability = calculate_lattice_stability(21 + i)
    efficiency = stability * 0.94 
    print(f"{el:<10} | {21 + i:<10} | {round(stability, 4):<10} | {round(efficiency, 4):<10}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = np.random.rand(10) * 2
mon = SpikeMonitor(group)
run(100*ms)