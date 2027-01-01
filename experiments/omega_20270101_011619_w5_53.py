import numpy as np
from brian2 import *
import sys

def calculate_system_metrics(plastic_conc):
    efficiency = 0.92
    e_in = plastic_conc * 2.0
    degradation = (plastic_conc * 0.5) / (1 + 0.1 * plastic_conc)
    stiffness = 10.0 + (0.85 * degradation * 10)
    energy_output = e_in * efficiency
    return stiffness, energy_output, e_in

print(f"{'Conc':<10} | {'Stiffness':<10} | {'E_In':<10} | {'E_Out':<10}")
print("-" * 45)

for p in np.linspace(0, 5, 6):
    k, e_out, e_in = calculate_system_metrics(p)
    print(f"{p:<10.2f} | {k:<10.3f} | {e_in:<10.3f} | {e_out:<10.3f}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.5

M = StateMonitor(group, 'v', record=True)
run(50*ms)

assert np.all(M.v <= 1.5), "System energy threshold exceeded"

print("-" * 45)
print("Simulation complete. System state: OPERATIONAL")