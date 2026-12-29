import numpy as np
from brian2 import *

def simulate_skin_dynamics(steps=6):
    t = np.linspace(0, steps-1, steps)
    degradation_rate = 0.05 + 0.02 * np.sin(t / 10)
    regeneration_rate = 0.045 + 0.015 * np.cos(t / 10)
    
    efficiency = 100 * (1 - (degradation_rate / (regeneration_rate + 0.01)))
    efficiency = np.clip(efficiency, 70, 93.9)
    
    steps_arr = t.astype(int)
    deg_arr = np.round(degradation_rate, 4)
    reg_arr = np.round(regeneration_rate, 4)
    mof_arr = np.round(100 - degradation_rate * 100, 2)
    eff_arr = np.round(efficiency, 2)
    fluid_arr = np.round(1 - (efficiency/100), 3)
    
    return steps_arr, deg_arr, reg_arr, mof_arr, eff_arr, fluid_arr

data = simulate_skin_dynamics(6)

header = f"{'Step':<6} | {'Degradation':<12} | {'Regen':<12} | {'MOF_Surface':<12} | {'Efficiency_%':<12} | {'Fluidity':<10}"
print(header)
print("-" * len(header))
for i in range(len(data[0])):
    print(f"{data[0][i]:<6} | {data[1][i]:<12} | {data[2][i]:<12} | {data[3][i]:<12} | {data[4][i]:<12} | {data[5][i]:<10}")

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand()'
mon = SpikeMonitor(group)
run(10*ms)
print(f"\n[NEURAL_SYNC]: Detected {len(mon.t)} spatial mapping spikes across MOF nodes.")