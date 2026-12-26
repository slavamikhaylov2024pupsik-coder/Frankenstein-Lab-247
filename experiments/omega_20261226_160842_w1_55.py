import numpy as np
from brian2 import *

# Reset Brian2 scope to prevent memory leaks in iterative environments
start_scope()

# SNN configuration: Simulating the adaptation layer
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.v = 'rand()'
group.I = 'rand() * 2'

# Calculation of efficiency decay vs adaptation cycles
cycles = 6
efficiency = 0.94 # Initial efficiency < 95%

# Header for table
print(f"{'Cycle':<8} | {'Input_Flux':<12} | {'Adapt_Rate':<12} | {'Efficiency':<12} | {'Entropy':<10}")
print("-" * 65)

for i in range(cycles):
    # Simulate adaptive degradation/reconfiguration
    decay = 0.01 * np.random.rand()
    efficiency -= decay
    
    cycle_data = {
        "Cycle": i + 1,
        "Input_Flux": 100 + i*5,
        "Adaptation_Rate": 0.05 + i*0.01,
        "Efficiency_Ratio": round(efficiency, 4),
        "Entropy_Exported": 0.001 * (i**2)
    }
    
    print(f"{cycle_data['Cycle']:<8} | {cycle_data['Input_Flux']:<12} | {cycle_data['Adaptation_Rate']:<12.2f} | {cycle_data['Efficiency_Ratio']:<12.4f} | {cycle_data['Entropy_Exported']:<10.4f}")

# Formula for Kinetic Reactivity (D3 integration)
def kinetic_calc(k, conc, temp):
    R = 8.314
    Ea = 5000
    return k * conc * np.exp(-Ea / (R * temp))

print("\nKinetic Check at 300K:", round(kinetic_calc(0.5, 0.1, 300), 6))