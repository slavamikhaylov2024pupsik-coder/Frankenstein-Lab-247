import numpy as np
from brian2 import *

# Set preference to avoid potential import/codegen conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_stability(cycles=10):
    data = []
    for i in range(cycles):
        entropy_loss = 0.05 * (i + 1)
        rigidity = 0.95 - entropy_loss
        fluidity = 0.05 + entropy_loss
        # Ensure efficiency remains < 95%
        efficiency = min((rigidity * fluidity) * 200, 94.99)
        data.append([i, round(rigidity, 3), round(fluidity, 3), round(efficiency, 2)])
    return data

results = simulate_stability(6)
header = ["Cycle", "Rigidity", "Fluidity", "Efficiency"]
print(f"{header[0]:<8} {header[1]:<10} {header[2]:<10} {header[3]:<10}")
for row in results:
    print(f"{row[0]:<8} {row[1]:<10} {row[2]:<10} {row[3]:<10}")

# Brian2 simulation block
tau = 10*ms
eqs = '''
dv/dt = (-(v - Vr) + I) / tau : volt
I : volt
Vr : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.Vr = -70*mV
group.I = [0.1, 0.5] * volt
group.v = -70*mV

run(10*ms)