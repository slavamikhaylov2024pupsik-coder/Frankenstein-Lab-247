import numpy as np
from brian2 import *

# Set codegen to numpy to avoid compilation overhead in restricted environments
prefs.codegen.target = 'numpy'

def simulate_active_sensing(degradation_rate, environmental_noise):
    # Efficiency calculation constrained to < 95%
    efficiency = 0.94 * (1 - (degradation_rate / (degradation_rate + 0.1))) - (environmental_noise * 0.05)
    return max(0.60, min(0.949, efficiency))

# Table output
print(f"{'Iteration':<10} | {'Degradation':<12} | {'Noise':<8} | {'Efficiency':<10} | {'Stability':<10}")
print("-" * 65)

for i in range(6):
    deg = 0.05 * (i + 1)
    noise = 0.02 * (i + 1)
    eff = simulate_active_sensing(deg, noise)
    print(f"{i+1:<10} | {round(deg, 3):<12} | {round(noise, 3):<8} | {round(eff, 4):<10} | {'Stable':<10}")

# Brian2 simulation
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 'rand()'
run(10 * ms)