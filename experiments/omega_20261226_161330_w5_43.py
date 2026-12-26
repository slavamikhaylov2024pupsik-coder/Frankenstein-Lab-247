import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, start_scope, ms

def simulate_cycle(steps=6):
    gamma = 1.76e11
    c = 3e8
    alpha = 0.5 
    degradation_rate = np.linspace(0.1, 0.9, steps)
    
    print(f"{'Step':<6} | {'Degradation':<12} | {'Spin_Current':<12} | {'Polarization':<12} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(steps):
        j_val = alpha * degradation_rate[i]
        p_mu = (gamma / c) * j_val
        efficiency = 0.94 - (0.05 * np.exp(degradation_rate[i]))
        
        print(f"{i:<6} | {round(degradation_rate[i], 3):<12} | {round(j_val, 4):<12} | {round(p_mu, 2):<12} | {round(efficiency * 100, 2):<10}")

simulate_cycle(6)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I_deg - v)/tau : 1
I_deg : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I_deg = 0.8
mon = StateMonitor(group, 'v', record=True)
run(50*ms)

stability_index = np.mean(mon.v) / 1.0
print(f"\n[STABILITY_CHECK] Mean state potential: {stability_index:.4f}")