import numpy as np
from brian2 import *

def simulate_device_efficiency():
    plastic_load = np.linspace(0.1, 0.9, 6)
    
    print(f"{'Plastic_Load':<15} | {'Efficiency':<12} | {'Threshold_mV':<15} | {'Relaxation_ms':<15} | {'Active_Nodes':<12}")
    print("-" * 80)
    
    for load in plastic_load:
        base_efficiency = 0.94
        entropy_loss = load * 0.12
        efficiency = base_efficiency - entropy_loss
        threshold = 20.0 + (load * 5.0)
        relaxation = 1.0 / (1.0 + load)
        nodes = int(load * 1000)
        
        print(f"{round(load, 2):<15} | {round(efficiency, 3):<12} | {round(threshold, 2):<15} | {round(relaxation, 3):<15} | {nodes:<12}")

simulate_device_efficiency()

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 60*mV) + I_ext) / tau : volt
I_ext : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -60*mV', method='euler')
neuron.I_ext = 15*mV
run(100*ms)