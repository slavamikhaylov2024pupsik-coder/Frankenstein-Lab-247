import numpy as np
from brian2 import prefs, NeuronGroup, ms, run, start_scope

# Disable Brian2's aggressive code generation to avoid environment-specific import errors
prefs.codegen.target = 'numpy'

def simulate_cycle(d_rate, s_eff, cycles=10):
    data = []
    rigidity = 1.0
    for i in range(cycles):
        decay = rigidity * d_rate
        repair = (1 - rigidity) * s_eff
        rigidity = rigidity - decay + repair
        efficiency = (repair / (decay + 1e-6)) * 0.90
        data.append([i, round(rigidity, 4), round(decay, 4), round(repair, 4), round(efficiency, 3)])
    return data

results = simulate_cycle(0.15, 0.12)

header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Decay':<8} | {'Repair':<8} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<10}")

start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - 0.5) + I)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 0.8
run(100 * ms)