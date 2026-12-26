import numpy as np
from brian2 import *

# Parameters for the Entropic Engine Cycle
# Efficiency < 95% due to Maxwell-Eyring viscous dissipation
cycles = 10
degradation_rate = 0.08
recovery_rate = 0.075
initial_rigidity = 100.0

data = []
current_rigidity = initial_rigidity

# Header for the table
print(f"{'Cycle':<8} | {'Rigidity':<10} | {'Degradation':<12} | {'Recovery':<10} | {'Efficiency %':<12}")
print("-" * 65)

for i in range(cycles):
    degradation = current_rigidity * degradation_rate
    recovery = (current_rigidity * 0.95) * recovery_rate
    current_rigidity = current_rigidity - degradation + recovery
    efficiency = (recovery / degradation) * 100
    
    data.append([i, round(current_rigidity, 3), round(degradation, 3), round(recovery, 3), round(efficiency, 2)])
    print(f"{i:<8} | {data[-1][1]:<10} | {data[-1][2]:<12} | {data[-1][3]:<10} | {data[-1][4]:<12}")

# Spiking neuron validation for structural maintenance
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
I_ext : 1
v_rest : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v_rest = 0.2
group.I_ext = 0.8
run(50*ms)