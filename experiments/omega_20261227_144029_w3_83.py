import numpy as np
from brian2 import *

def simulate_bmo(cycles=10):
    np.random.seed(42)
    degradation_rate = np.random.uniform(0.01, 0.05, cycles)
    efficiency = 0.85 * (1 - degradation_rate)
    metabolic_output = efficiency * 120
    
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Integrity':<10} | {'Flux':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        print(f"{i+1:<8} | {degradation_rate[i]:<12.4f} | {1-degradation_rate[i]:<10.4f} | {metabolic_output[i]:<10.2f} | {efficiency[i]*100:<10.2f}%")
    
    return efficiency

simulate_bmo(6)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.2
M = StateMonitor(group, 'v', record=True)
run(50*ms)