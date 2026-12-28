import numpy as np
from brian2 import *

def simulate_system(steps=10):
    # Ensure efficiency < 95% (0.95)
    degradation_rate = np.linspace(0.01, 0.05, steps)
    efficiency = 0.94 - (degradation_rate * 2) 
    power_output = degradation_rate * 500 * efficiency
    fluid_flow = np.sqrt(power_output) * 10
    stability = np.exp(-degradation_rate * 10)
    
    header = f"{'Step':<6} | {'Degradation':<12} | {'Eff %':<8} | {'Power':<8} | {'Flow':<8} | {'Stability':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        print(f"{i:<6} | {degradation_rate[i]:<12.4f} | {efficiency[i]*100:<8.2f} | {power_output[i]:<8.2f} | {fluid_flow[i]:<8.2f} | {stability[i]:<8.4f}")

simulate_system(10)

start_scope()
# Define simple leaky integrator
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(7, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
mon = SpikeMonitor(neurons)
run(50*ms)

print("\nSpike count per 7-fold channel:")
print(list(mon.count))