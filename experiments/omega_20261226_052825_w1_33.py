import numpy as np
from brian2 import prefs, NeuronGroup, ms, run

# Fix Brian2 environment preferences to prevent initialization errors
prefs.codegen.target = 'numpy'

# Simulation of Entropy-to-SOT conversion efficiency
t = np.linspace(0, 100, 10)
degradation_rate = 0.05 * np.exp(-0.01 * t)
switching_prob = 0.5 * (1 - np.exp(-degradation_rate * 10))

# Efficiency check: system degradation provides energy for computation
# Efficiency is kept below 95% (0.95)
efficiency = (switching_prob / (degradation_rate + 0.01)) * 0.15 

# Manual table construction
headers = ["Time_Step", "Degradation", "SOT_Prob", "Efficiency", "Stability"]
rows = []
for i in range(10):
    rows.append([i+1, degradation_rate[i], switching_prob[i], efficiency[i], 1 - (efficiency[i] * 0.5)])

print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 65)
for row in rows:
    print(f"{row[0]:<10} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Spiking neural architecture logic for the transducer
tau = 10*ms
eqs = '''
dv/dt = (I_sot - v)/tau : 1
I_sot : 1
'''
group = NeuronGroup(100, eqs, threshold='v>1', reset='v=0')
group.I_sot = 'rand()'
run(10*ms)