import numpy as np
from brian2 import *

def calculate_system_metrics():
    time_steps = 100
    degradation_rate = 0.02
    regeneration_efficiency = 0.85
    
    headers = ["Time", "Integrity", "Signal_Hz", "Energy_uJ", "Efficiency"]
    data = []
    current_integrity = 1.0
    
    for t in range(time_steps):
        decay = current_integrity * degradation_rate
        signal = decay * 1000
        current_integrity -= (decay - (decay * regeneration_efficiency))
        
        if t % 10 == 0:
            data.append([
                t, 
                round(current_integrity, 4), 
                round(signal, 2), 
                round(decay * 50, 4), 
                round(0.94 * (current_integrity), 3)
            ])
    return headers, data

headers, rows = calculate_system_metrics()
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
for row in rows:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*10'
mon = SpikeMonitor(group)
run(100*ms)
print(f"\nDetected Neural Spikes: {len(mon.t)} pulses across {len(group)} sensors.")