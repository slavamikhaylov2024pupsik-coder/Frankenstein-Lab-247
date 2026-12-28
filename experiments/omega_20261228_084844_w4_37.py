import numpy as np
from brian2 import *

def simulate_noga_efficiency(n_iterations=6):
    headers = ["Iteration", "Degradation", "Efficiency", "Threshold", "Status"]
    data = []
    damage_threshold = 0.95
    efficiency = 0.94
    
    for i in range(n_iterations):
        degradation = 0.02 * (i + 1)
        adaptation_gain = degradation * 0.5 
        current_efficiency = efficiency - degradation + adaptation_gain
        current_threshold = damage_threshold + (adaptation_gain * 0.1)
        status = "Stable_Cycle" if current_efficiency > 0.8 else "Collapse"
        data.append([i + 1, round(degradation, 3), round(current_efficiency, 4), round(current_threshold, 4), status])
        efficiency = current_efficiency
    return headers, data

headers, results = simulate_noga_efficiency()
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<15}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<15}")

# Re-initialize scope to ensure clean state
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
syn = Synapses(group, group, on_pre='v += 10*mV')
syn.connect(condition='i != j')
run(10*ms)