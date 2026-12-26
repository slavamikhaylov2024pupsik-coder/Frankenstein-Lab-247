import numpy as np
from brian2 import *

# Simulation of Degenerative Energy Harvesting (Efficiency < 95%)
def simulate_entropy_harvesting(t_steps=10):
    # Reset Brian2 scope to avoid conflicts
    start_scope()
    
    k_deg = 0.042
    time = np.linspace(0, t_steps - 1, t_steps)
    
    # Ensure efficiency < 0.95
    power = 15.5 * np.exp(-k_deg * time) * np.random.normal(1.0, 0.05, t_steps)
    efficiency = 0.85 * (1 - 0.1 * np.exp(-k_deg * time))
    
    deg_idx = np.round(1 - np.exp(-k_deg * time), 3)
    pwr_out = np.round(power, 2)
    eff_rat = np.round(efficiency, 3)
    
    # Print table
    header = f"{'Time':<10} | {'Degradation':<12} | {'Power(uW)':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(t_steps):
        print(f"{int(time[i]):<10} | {deg_idx[i]:<12} | {pwr_out[i]:<10} | {eff_rat[i]:<10}")

simulate_entropy_harvesting(6)

# SNN setup for EMG-VR interaction
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand()'
mon = SpikeMonitor(group)
run(50*ms)