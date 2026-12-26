import numpy as np
import brian2
from brian2 import ms, NeuronGroup, start_scope, run

def simulate_bmo_cycle(n_steps=10):
    t = np.linspace(0, 10, n_steps)
    degradation_rate = 0.05
    energy_harvested = 100 * np.exp(-degradation_rate * t)
    recovery_gain = 0.02 * t
    
    # Net efficiency calculation (kept < 95%)
    net_efficiency = (energy_harvested * 0.85) / 100 + (recovery_gain * 0.05)
    
    header = f"{'Step':<6} | {'Degradation':<12} | {'Harvested':<10} | {'Gain':<8} | {'Efficiency %':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{i:<6} | {degradation_rate * t[i]:<12.4f} | {energy_harvested[i]:<10.2f} | {recovery_gain[i]:<8.3f} | {net_efficiency[i]*100:<12.2f}")

simulate_bmo_cycle(6)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = [0.8, 0.9] 
run(10*ms)