import numpy as np
from brian2 import start_scope, NeuronGroup, SpikeMonitor, run, ms

def simulate_actuator_cycle(steps=100):
    t = np.linspace(0, 10, steps)
    degradation_rate = 0.05
    E = np.exp(-degradation_rate * t) + 0.1 * np.sin(t * 2)
    Rigidity = 1.0 - (1.0 - E) * 0.9
    Fluidity = 1.0 - Rigidity
    Efficiency = 0.92 * Rigidity
    
    header = f"{'Step':<8} | {'Degradation':<12} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    indices = np.linspace(0, steps-1, 6, dtype=int)
    for i in indices:
        print(f"{i:<8} | {E[i]:<12.3f} | {Rigidity[i]:<10.3f} | {Fluidity[i]:<10.3f} | {Efficiency[i]:<10.3f}")

simulate_actuator_cycle(100)

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = '0.5 + 0.5 * rand()'
mon = SpikeMonitor(group)
run(100*ms)
print(f"\nAverage Spiking Frequency (Hz): {len(mon.t)/0.1:.2f}")