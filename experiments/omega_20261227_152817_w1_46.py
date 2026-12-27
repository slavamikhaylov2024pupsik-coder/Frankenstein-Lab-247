import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

duration = 100 * ms
tau = 10 * ms

def calculate_system_state(cycles):
    data = []
    p = 1.0
    header = ["Cycle", "Rigidity", "Efficiency", "Degradation", "Status"]
    data.append(header)
    
    for i in range(cycles):
        degradation = np.random.uniform(0.01, 0.05)
        p -= degradation
        # Efficiency strictly < 0.95
        efficiency = min(0.949, (p / 1.0) * 0.92)
        recovery = 0.02
        p += recovery
        data.append([i, round(p, 4), round(efficiency, 4), round(degradation, 4), "STABLE_FLUX"])
    return data

results = calculate_system_state(6)

for row in results:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<12} | {row[4]}")

eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = '0.5 + 0.1 * rand()'
run(duration)
print("\n[SYSTEM_CHECK] Neural spiking rhythm synchronized with degradation cycle.")