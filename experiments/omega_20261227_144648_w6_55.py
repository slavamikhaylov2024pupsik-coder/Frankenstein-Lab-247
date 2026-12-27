import numpy as np
from brian2 import *

def calculate_system_dynamics(steps=6):
    headers = ["Step", "Decay_Rate", "Rigidity", "Fluidity", "Efficiency", "Stability"]
    data = []
    for i in range(steps):
        decay_rate = np.random.uniform(0.1, 0.9)
        rigidity = 1.0 - (decay_rate * 0.15)
        fluidity = 1.0 - rigidity
        power_output = decay_rate * 0.85
        
        data.append([
            i + 1,
            round(decay_rate, 4),
            round(rigidity, 4),
            round(fluidity, 4),
            round(power_output * 94.9, 2),
            round(1.0 - abs(rigidity - fluidity), 4)
        ])
    return headers, data

def run_snn_control():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (0.5 - v)/tau : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>0.4', reset='v=0', method='euler')
    G.v = 'rand()'
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

headers, rows = calculate_system_dynamics(6)
spikes = run_snn_control()

print(f"{headers[0]:<6} {headers[1]:<12} {headers[2]:<10} {headers[3]:<10} {headers[4]:<12} {headers[5]:<10}")
for row in rows:
    print(f"{row[0]:<6} {row[1]:<12} {row[2]:<10} {row[3]:<10} {row[4]:<12} {row[5]:<10}")

print(f"\nTotal Control Spikes: {spikes}")