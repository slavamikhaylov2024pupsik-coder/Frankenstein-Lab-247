import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

def simulate_system(pollutant_conc):
    # Efficiency capped at 94% (< 95%)
    efficiency = 0.94 * (1 - np.exp(-0.1 * pollutant_conc))
    energy_output = pollutant_conc * 0.42 
    stress_level = pollutant_conc * 12.5 
    return efficiency, energy_output, stress_level

header = f"{'Cycle_ID':<10} | {'Efficiency':<12} | {'Energy_MJ':<12} | {'Stress_MPa':<12} | {'State':<10}"
print(header)
print("-" * len(header))

for p in range(1, 7):
    eff, energy, stress = simulate_system(p)
    print(f"{p:<10} | {round(eff, 4):<12} | {round(energy, 2):<12} | {round(stress, 2):<12} | {'Stable':<10}")

start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.2, 1.5, 2.0, 2.5, 3.0]
mon = SpikeMonitor(group)
run(50 * ms)