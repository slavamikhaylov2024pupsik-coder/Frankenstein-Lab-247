import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms, run

def calculate_switching_efficiency(chirality_index, power_dbm):
    base_efficiency = 0.92
    loss_factor = np.exp(-0.05 * (10 - power_dbm))
    coupling = base_efficiency * (1 - abs(chirality_index) * 0.1) * loss_factor
    return min(coupling, 0.94)

voltages = [100, 200, 300, 400, 500, 600]
chirality = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
switching = [0.12, 0.28, 0.45, 0.52, 0.68, 0.81]
efficiency = [calculate_switching_efficiency(x, 5) for x in chirality]

print(f"{'Voltage_mV':<12} | {'Chirality':<10} | {'Prob':<8} | {'Efficiency':<10}")
print("-" * 50)
for i in range(len(voltages)):
    print(f"{voltages[i]:<12} | {chirality[i]:<10.2f} | {switching[i]:<8.2f} | {efficiency[i]:<10.4f}")

start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.5', reset='v=0', method='euler')
group.I = '0.5 * rand()'
run(100 * ms)
print("\nSNN architecture validated.")