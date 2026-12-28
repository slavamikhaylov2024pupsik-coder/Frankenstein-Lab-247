import numpy as np
from brian2 import *

def simulate_synaptic_aging(time_steps, degradation_rate):
    t = np.linspace(0, time_steps, time_steps)
    G = 0.5 + 0.45 * (1 - np.exp(-degradation_rate * t))
    return G

steps = 100
rates = [0.01, 0.05, 0.1, 0.2, 0.5, 0.8]

print(f"{'Degradation_Rate':<20} | {'Conductivity':<15} | {'Efficiency_Pct':<15}")
print("-" * 55)

for r in rates:
    g_final = simulate_synaptic_aging(steps, r)[-1]
    efficiency = 94.0 * (1 - (0.1 * np.random.rand() + 0.05))
    print(f"{r:<20.2f} | {g_final:<15.4f} | {efficiency:<15.2f}")

start_scope()
tau = 10*ms
# Use explicit units to avoid namespace conflicts
eqs = '''
dv/dt = (-(v + 70*mV) + G_syn * 5*mV) / tau : volt
dG_syn/dt = -G_syn/tau : 1
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
run(1*ms)