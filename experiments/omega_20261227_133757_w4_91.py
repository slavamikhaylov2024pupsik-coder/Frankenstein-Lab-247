import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

def simulate_system(steps=1000):
    degradation_rate = np.random.uniform(0.01, 0.05, steps)
    potential = np.cumsum(degradation_rate) * 0.1
    efficiency = 0.94 * np.exp(-0.02 * potential)
    time_step = np.arange(steps)
    photon_coherence = efficiency * 0.98
    system_stability = np.clip(1.0 - (efficiency * 0.05), 0, 1)
    return np.column_stack((time_step, degradation_rate, potential, efficiency, photon_coherence, system_stability))

data = simulate_system()

header = ["Time_Step", "Degradation_Rate", "Control_Potential_V", "Q_Factor_Efficiency", "Photon_Coherence", "System_Stability"]
print(f"{header[0]:<10} | {header[1]:<16} | {header[2]:<19} | {header[3]:<19} | {header[4]:<16} | {header[5]:<16}")
print("-" * 115)
for row in data[:6]:
    print(f"{int(row[0]):<10} | {row[1]:<16.4f} | {row[2]:<19.4f} | {row[3]:<19.4f} | {row[4]:<16.4f} | {row[5]:<16.4f}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*5'
run(10*ms)