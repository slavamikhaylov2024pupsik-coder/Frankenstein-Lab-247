import numpy as np
from brian2 import *

def simulate_cycle(steps=10):
    headers = ["Cycle", "Efficiency", "Entropy_Level", "SNN_Spike_Rate", "Rigidity_Index"]
    data = []
    efficiency = 0.94
    entropy = 0.01
    
    for i in range(steps):
        noise = np.random.normal(0, 0.02)
        efficiency = (efficiency * 0.99) + (noise * 0.5)
        entropy += 0.005
        
        data.append([
            i + 1,
            round(efficiency, 4),
            round(entropy, 4),
            round(10 * entropy, 2),
            round(1 - entropy, 4)
        ])
    return headers, data

headers, results = simulate_cycle(6)
print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<15} {headers[3]:<16} {headers[4]:<15}")
for row in results:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<15} {row[3]:<16} {row[4]:<15}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*10'
mon = SpikeMonitor(group)
run(10*ms)
print(f"\nSNN operational spikes generated: {len(mon.t)}")