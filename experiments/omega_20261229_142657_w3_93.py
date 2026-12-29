import numpy as np
from brian2 import *

def simulate_adr_cycle(cycles=6):
    header = ["Cycle", "Degradation", "Healing", "Integrity", "Efficiency"]
    data = []
    efficiency = 0.94
    for i in range(cycles):
        degradation = np.random.uniform(0.05, 0.12)
        healing = degradation * (1.0 - (0.02 * i))
        integrity = 1.0 - degradation + healing
        efficiency -= 0.005
        
        data.append([
            i + 1,
            round(degradation, 4),
            round(healing, 4),
            round(integrity, 4),
            round(efficiency, 3)
        ])
    return header, data

header, rows = simulate_adr_cycle()
print(f"{header[0]:<8} {header[1]:<12} {header[2]:<10} {header[3]:<10} {header[4]:<10}")
for row in rows:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<10} {row[3]:<10} {row[4]:<10}")

prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''

G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
G.v = -70*mV
G.v_rest = -70*mV
G.I = 10*mV
run(10*ms)