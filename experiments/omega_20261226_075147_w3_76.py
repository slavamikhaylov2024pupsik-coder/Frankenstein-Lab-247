import numpy as np
import brian2
from brian2 import ms, NeuronGroup, start_scope, run

def simulate_entropy_cycle(cycles=6):
    np.random.seed(42)
    decay_rate = np.random.uniform(0.05, 0.20, cycles)
    rigidity = 1.0 / (1.0 - decay_rate)
    efficiency = (1.0 - decay_rate) * 0.94
    
    status = ['Stable' if e > 0.80 else 'Reconfiguring' for e in efficiency]
    
    header = f"{'Cycle':<8} | {'Entropy':<10} | {'Rigidity':<10} | {'Eff %':<8} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        print(f"{i+1:<8} | {decay_rate[i]:.4f}     | {rigidity[i]:.4f}     | {efficiency[i]*100:.2f}   | {status[i]}")

simulate_entropy_cycle(6)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (v_target - v)/tau : 1
v_target : 1
'''
neurons = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
neurons.v_target = 0.9
run(100*ms)