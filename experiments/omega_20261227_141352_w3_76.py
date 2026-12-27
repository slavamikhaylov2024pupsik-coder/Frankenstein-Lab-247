import numpy as np
from brian2 import *

# Constants for the aging memristive junction
alpha = 0.05
degradation_rate = 0.012

def simulate_system(steps=10):
    time = np.linspace(0, steps, steps)
    degradation = 1 - np.exp(-degradation_rate * time)
    resistance = 1000 * np.exp(alpha * degradation)
    efficiency = 0.94 * (1 - degradation * 0.1) 
    power_out = 5.0 * (1 / resistance) * 1000
    state = ["Rigid" if d < 0.3 else "Fluid" for d in degradation]
    
    header = f"{'Step':<6} | {'Degrad':<8} | {'Resist':<8} | {'Eff':<8} | {'Power':<8} | {'State':<6}"
    print(header)
    print("-" * len(header))
    for i in range(steps):
        print(f"{int(time[i]):<6} | {degradation[i]:.4f}   | {resistance[i]:.2f}   | {efficiency[i]:.4f}   | {power_out[i]:.4f}   | {state[i]:<6}")

simulate_system(10)

# SNN spiking validation with explicit namespace to avoid import conflicts
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
tau = 10*ms : second
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.I = 1.5
run(100*ms)