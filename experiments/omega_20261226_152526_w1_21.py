import numpy as np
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

# Header for table
print(f"{'Cycle':<8} | {'Energy_J':<10} | {'Degradation':<12} | {'Regen':<8} | {'Eff_Percent':<10}")
print("-" * 65)

for t in range(time_steps):
    next_e, reg = simulate_cycle(current_energy, current_degradation)
    efficiency = (reg / current_degradation) * 100
    
    print(f"{t:<8} | {round(current_energy, 2):<10} | {round(current_degradation, 2):<12} | {round(reg, 2):<8} | {round(efficiency, 2):<10}")
    
    current_energy = next_e
    current_degradation *= 0.95

# Brian2 validation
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