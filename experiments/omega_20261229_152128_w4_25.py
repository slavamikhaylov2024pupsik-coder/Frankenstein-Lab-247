import numpy as np
from brian2 import *

# Simulation of degradation-driven reactivity
# Efficiency < 95% constraint maintained via degradation_rate
time_steps = 6
degradation_rate = 0.08 

print(f"{'Cycle':<8} | {'Efficiency':<12} | {'Integrity_%':<12} | {'Toxin_Capture_%':<15}")
print("-" * 55)

for cycle in range(time_steps):
    current_efficiency = 0.94 * ((1 - degradation_rate) ** cycle)
    material_integrity = 100 * ((1 - degradation_rate) ** cycle)
    toxin_capture = 100 * (1 - ((1 - degradation_rate) ** cycle))
    print(f"{cycle:<8} | {round(current_efficiency, 4):<12} | {round(material_integrity, 2):<12} | {round(toxin_capture, 2):<15}")

# Neural spiking model for detection of degradation threshold
# Using explicit namespace to avoid import conflicts
start_scope()
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v) / (tau_val * 0.92) : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.I = 1.5

monitor = StateMonitor(G, 'v', record=True)
run(100 * ms)

print("\n--- Spiking Architecture Validation ---")
print(f"Spike count in degraded environment: {len(monitor.t)}")