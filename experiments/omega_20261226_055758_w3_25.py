import numpy as np
from brian2 import *

def simulate_degradation_cycle(n_steps=10):
    data = []
    rigidity = 1.0
    fluidity = 0.0
    energy = 0.94
    entropy = 0.01
    
    data.append(["Step", "Rigidity", "Fluidity", "Efficiency", "Entropy"])
    
    for i in range(n_steps):
        degradation = entropy * 1.5
        rigidity -= degradation
        fluidity += degradation
        energy -= (degradation * 0.1)
        
        data.append([i, round(rigidity, 4), round(fluidity, 4), round(energy, 4), round(entropy, 4)])
        entropy += 0.02
        
    return data

results = simulate_degradation_cycle(6)

for row in results:
    print(f"{str(row[0]):<6} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<10} | {str(row[4]):<10}")

prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
group.I = [12, 14]*mV
monitor = SpikeMonitor(group)
run(50*ms)