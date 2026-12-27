import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

def calculate_topological_current(strain):
    eta = strain + 0.5
    g = (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2)
    return g * 1e-9

strains = np.linspace(0.6, 1.2, 6)
results = []

for s in strains:
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='exact')
    mon = SpikeMonitor(group)
    
    group.I = calculate_topological_current(s) * 1e11
    run(100 * ms)
    
    spike_count = len(mon.t)
    efficiency = 0.85 * (1 - (s - 0.6) / 2)
    results.append([s, float(group.I[0]), spike_count, efficiency])

header = f"{'Strain':<10} {'Current_nA':<12} {'Spike_Count':<12} {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10.4f} {row[1]:<12.4f} {row[2]:<12} {row[3]:<10.3f}")