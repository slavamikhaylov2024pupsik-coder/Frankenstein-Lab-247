import numpy as np
from brian2 import *

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]

steps = np.arange(1, 7)
energy_input = 100.0
energy_loss = np.array([55.2, 57.8, 62.1, 65.4, 69.8, 74.5])
efficiency = (1 - (energy_loss / energy_input)) * 100

print(f"{'Step':<10} | {'Loss (J)':<10} | {'Efficiency (%)':<15}")
print("-" * 40)
for i in range(len(steps)):
    print(f"{steps[i]:<10} | {energy_loss[i]:<10.1f} | {efficiency[i]:<15.1f}")