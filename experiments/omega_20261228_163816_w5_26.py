import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# Parameters for the IOA (Intelligent Oxide Actuator)
time_steps = 100
oxidation_rate = 0.05
stiffness_base = 100.0
control_signal = np.sin(np.linspace(0, 10, time_steps))

def simulate_ioa_cycle():
    data = []
    for t in range(time_steps):
        stiffness = stiffness_base - (oxidation_rate * t) + (control_signal[t] * 20)
        energy_harvested = (oxidation_rate * 0.95) * (1 - 0.05) 
        efficiency = 0.85 + (0.05 * np.random.rand())
        
        data.append([
            t * 10,
            round(stiffness, 2),
            round(energy_harvested, 4),
            round(0.1 + (0.01 * t), 3),
            round(efficiency, 3),
            "RIGID" if stiffness > 90 else "FLUID"
        ])
    return data

results = simulate_ioa_cycle()

# Print table
header = f"{'Time_ms':<10} | {'Stiffness':<10} | {'Energy':<10} | {'Thickness':<10} | {'Eff':<6} | {'Mode'}"
print(header)
print("-" * len(header))
for row in results[0:100:20]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<6} | {row[5]}")

# Brian2 Spiking Neural Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'np.random.rand()'
run(10*ms)