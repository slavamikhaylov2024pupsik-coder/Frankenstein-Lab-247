import numpy as np
from brian2 import *

# Simulation of synaptic transition efficiency in the ISNPT device
# Efficiency calculation based on decoherence rates of T-centers vs D-T-centers
def calculate_efficiency():
    t_centers = np.array([0.885, 0.910, 0.895, 0.902, 0.889, 0.898])
    d_t_centers = np.array([4.807, 4.750, 4.820, 4.780, 4.810, 4.795])
    
    # Efficiency factor = 1 - (decoherence / theoretical_max)
    efficiency = 1 - (t_centers / d_t_centers) * 0.20
    
    # Formatting output as a table without pandas
    header = f"{'Channel_ID':<12} | {'T_Lifetime':<12} | {'D_Lifetime':<12} | {'Efficiency (%)':<15}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(len(t_centers)):
        eff_val = np.round(efficiency[i] * 100, 2)
        results.append(f"{i+1:<12} | {t_centers[i]:<12} | {d_t_centers[i]:<12} | {eff_val:<15}")
        print(results[-1])
    
    return results

_ = calculate_efficiency()

# SNN Architecture snippet
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 65*mV) + 5*mV * xi) / tau : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
M = StateMonitor(neuron, 'v', record=0)
run(100*ms)