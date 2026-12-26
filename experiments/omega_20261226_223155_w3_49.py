import numpy as np
from brian2 import *

def simulate_neuro_ionic_cycle(cycles=10):
    prefs.codegen.target = 'numpy'
    capacity = np.linspace(1.0, 0.85, cycles)
    plasticity = np.log1p(np.arange(cycles)) * 0.05
    efficiency = (capacity * (1 + plasticity)) * 0.92
    
    cycle_arr = np.arange(1, cycles + 1)
    cap_arr = np.round(capacity, 4)
    neu_arr = np.round(plasticity, 4)
    eff_arr = np.round(efficiency, 4)
    deg_arr = np.round(1 - capacity, 4)
    
    header = f"{'Cycle':<8} {'Capacity':<15} {'Adaptation':<15} {'Efficiency':<15} {'Degradation':<15}"
    print(header)
    print("-" * len(header))
    for i in range(cycles):
        print(f"{cycle_arr[i]:<8} {cap_arr[i]:<15} {neu_arr[i]:<15} {eff_arr[i]:<15} {deg_arr[i]:<15}")

simulate_neuro_ionic_cycle(6)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - (-70*mV)) + I_degradation)/tau : volt
I_degradation : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I_degradation = '0.1 * mV'
run(100*ms)