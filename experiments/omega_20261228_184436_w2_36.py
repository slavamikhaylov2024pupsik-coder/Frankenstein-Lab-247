import numpy as np
from brian2 import *

# Model: Spiking Control of Chemical Degradation Cycle
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 'rand() * 2'

# Simulation of efficiency metrics under degradation flux
def calculate_system_metrics():
    steps = 6
    data = []
    for i in range(steps):
        degradation_rate = 0.05 + (i * 0.12)
        efficiency = 94.2 - (degradation_rate * 40)
        stiffness = 1.0 / (1.0 + degradation_rate)
        recovery_time = 5.0 + (degradation_rate * 15)
        data.append([i, degradation_rate, round(efficiency, 2), round(stiffness, 3), round(recovery_time, 2)])
    return data

results = calculate_system_metrics()

# Print table without pandas
header = f"{'Cycle_ID':<10} | {'Deg_Rate':<10} | {'Eff_pct':<10} | {'Stiff':<10} | {'Rec_ms':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.3f} | {row[4]:<10.2f}")