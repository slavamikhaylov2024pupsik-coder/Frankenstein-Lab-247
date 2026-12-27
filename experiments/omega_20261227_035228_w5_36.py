import numpy as np
from brian2 import *

start_scope()

taum = 10 * ms
eqs = '''
dv/dt = (I - v) / taum : 1 (unless refractory)
I : 1
dI/dt = -I / (5 * ms) : 1
'''

group = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = 'rand() * 2.0'

syn = Synapses(group, group, on_pre='I_post += 0.2')
syn.connect(p=0.15)

time_steps = np.linspace(0, 100, 10)
degradation_rate = []
power_output = []
stiffness = []
fluidity = []
net_efficiency = []

np.random.seed(42)
for t_step in time_steps:
    deg = 0.5 + 0.4 * np.sin(t_step * 0.1) + 0.1 * np.random.randn()
    pow_gen = deg * 45.5  
    stiff = max(0.01, 1.0 - deg) 
    fluid = deg
    eff = max(10.0, min(94.9, 85.0 - (deg * 15.0) + (np.random.rand() * 5.0))) 
    
    degradation_rate.append(deg)
    power_output.append(pow_gen)
    stiffness.append(stiff)
    fluidity.append(fluid)
    net_efficiency.append(eff)

print("--- PARACONSISTENT FUSION: AUTONOMIC ARCHITECT_LOG ---")
header = f"{'Time_Sec':<12} | {'Deg_Rate':<10} | {'Power_mW':<10} | {'Stiffness':<10} | {'Fluidity':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))

for t, d, p, s, f, e in zip(time_steps, degradation_rate, power_output, stiffness, fluidity, net_efficiency):
    print(f"{t:<12.1f} | {d:<10.3f} | {p:<10.3f} | {s:<10.3f} | {f:<10.3f} | {e:<12.3f}")

run(50 * ms)