import numpy as np
from brian2 import *

def simulate_oscillator(cycles=6):
    T = np.linspace(0, 10, cycles)
    efficiency = 0.94 - (0.01 * np.sqrt(T + 1))
    pressure = 100 + 50 * np.sin(T)
    state = ['Rigid' if p > 120 else 'Fluid' for p in pressure]
    
    cycle_list = list(range(1, cycles + 1))
    pressure_list = list(pressure)
    state_list = state
    eff_list = list(efficiency * 100)
    deg_list = list(0.05 + 0.002 * T)
    ent_list = list(0.01 * (T**1.2))
    
    print(f"{'Cycle':<8} {'Pressure_bar':<14} {'Phase_State':<12} {'Efficiency_pct':<16} {'Degradation':<12} {'Entropy_Growth':<15}")
    for c, p, s, e, d, en in zip(cycle_list, pressure_list, state_list, eff_list, deg_list, ent_list):
        print(f"{c:<8} {p:<14.2f} {s:<12} {e:<16.2f} {d:<12.4f} {en:<15.4f}")

simulate_oscillator(6)

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.2
mon = StateMonitor(group, 'v', record=True)
run(100*ms)