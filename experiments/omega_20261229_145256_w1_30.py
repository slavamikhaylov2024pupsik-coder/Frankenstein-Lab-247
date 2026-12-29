import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_cycle(degradation_rate, efficiency):
    k = 0.85 
    stable_power = (degradation_rate * k) * efficiency
    return stable_power

rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

header = f"{'Degradation':<15} | {'Power_mW':<12} | {'State':<15} | {'Entropy':<10} | {'Phase_Rad':<10}"
print(header)
print("-" * len(header))

for r in rates:
    power = simulate_cycle(r, 0.92) 
    row = {
        "Degradation_Index": r,
        "Power_Output_mW": round(power * 10, 4),
        "SFQ_Switch_State": "Superconductive",
        "System_Entropy": round(1 - power, 4),
        "Phase_Shift_Rad": round(np.pi * r, 4)
    }
    print(f"{row['Degradation_Index']:<15} | {row['Power_Output_mW']:<12} | {row['SFQ_Switch_State']:<15} | {row['System_Entropy']:<10} | {row['Phase_Shift_Rad']:<10}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 0.1) + I)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
group.v = 0
group.I = 0.8
run(50*ms)