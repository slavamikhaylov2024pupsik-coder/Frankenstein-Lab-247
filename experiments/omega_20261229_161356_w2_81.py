import numpy as np
from brian2 import *

def simulate_cycle(steps=6):
    data = []
    e_base = 2.5
    d_rate = 0.08
    for i in range(steps):
        degradation = d_rate * (i + 1)
        stiffness = e_base * (1 - degradation) + (degradation * 0.92)
        efficiency = (stiffness / e_base) * 100
        data.append([i, round(degradation, 3), round(stiffness, 3), round(efficiency, 2)])
    return data

results = simulate_cycle()

print(f"{'Cycle':<8} | {'Degradation':<12} | {'Stiffness':<10} | {'Efficiency':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10}")

prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
v0 = 10*mV
eqs = 'dv/dt = (v0 - v)/tau : volt'
group = NeuronGroup(10, eqs, threshold='v > 9*mV', reset='v = 0*mV', method='exact')
group.v = 'rand() * 5*mV'
mon = SpikeMonitor(group)
run(100*ms)