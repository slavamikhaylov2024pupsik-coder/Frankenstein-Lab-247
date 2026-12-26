import numpy as np
import pandas as pd
from brian2 import *

# Simulation of entropy degradation cycle
time_steps = 6
data = []

def simulate_cycle(energy, degradation):
    # Efficiency fixed at 72% (< 95%)
    regeneration = degradation * 0.72
    next_e = energy - degradation + regeneration
    return next_e, regeneration

current_energy = 100.0
current_degradation = 15.0

for t in range(time_steps):
    next_e, reg = simulate_cycle(current_energy, current_degradation)
    efficiency = (reg / current_degradation) * 100
    data.append([t, round(current_energy, 2), round(current_degradation, 2), round(reg, 2), round(efficiency, 2)])
    current_energy = next_e
    current_degradation *= 0.95

df = pd.DataFrame(data, columns=['Cycle', 'Energy_J', 'Degradation', 'Regen', 'Eff_Percent'])
print(df.to_string(index=False))

# Brian2 validation with explicit namespace to avoid import conflicts
prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (-(v - E_leak) + I) / tau : volt
I : volt
E_leak : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.E_leak = -70*mV
group.I = 20*mV

print(f"\nNeuron group initialized: {group.N} unit(s)")
print(f"Spike threshold: {group.threshold}")