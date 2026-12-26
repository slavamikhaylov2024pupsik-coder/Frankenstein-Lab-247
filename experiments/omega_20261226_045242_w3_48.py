import numpy as np
from brian2 import *

def simulate_actuator_cycle(cycles=6):
    header = f"{'Cycle':<8} | {'Phase':<8} | {'Efficiency':<12} | {'Neural_Hz':<10} | {'Torque_Nm':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(1, cycles + 1):
        efficiency = 94.0 - (i * 2.5)
        state = "Rigid" if i % 2 != 0 else "Fluid"
        spikes = 20 + (i * 5)
        torque = 1.2 / (1 + (0.042 * i))
        
        print(f"{i:<8} | {state:<8} | {efficiency:<12.2f} | {spikes:<10} | {torque:<10.4f}")

simulate_actuator_cycle()

print(f"\nChemical Motif: C[Si](C)(O[Fe]O)O")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext)/tau : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
print(f"\nNeuro-Interface Model: {group.N} nodes initialized.")