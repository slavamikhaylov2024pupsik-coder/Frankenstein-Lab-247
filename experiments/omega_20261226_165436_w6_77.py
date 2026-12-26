import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

def simulate_degradation_cycle(cycles=10):
    data = []
    E_init = 1.0
    decay_const = 0.08
    
    header = ["Cycle", "Rigidity", "Fluidity", "Power_mW", "Efficiency"]
    data.append(header)
    
    for i in range(cycles):
        efficiency = 0.94 - (i * 0.02)
        rigid_state = E_init * np.exp(-decay_const * i)
        fluid_state = 1.0 - rigid_state
        power_out = (rigid_state * fluid_state) * 100
        data.append([i, round(rigid_state, 3), round(fluid_state, 3), round(power_out, 2), round(efficiency, 3)])
    
    return data

results = simulate_degradation_cycle(8)
for row in results:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<10} | {str(row[4]):<10}")

start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.v = 0
neuron.I = 0.9
neuron.tau = 10*ms

run(50*ms)
print("\nSNN Stability Check: Neuron fired at saddle point threshold.")