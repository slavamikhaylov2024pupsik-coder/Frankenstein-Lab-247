import numpy as np
from brian2 import *

# Simulation of Neuro-Interface Drift Compensation via Sensor Degradation
# Parameters: T=time (ms), D=degradation_rate, S=signal_integrity
t_axis = np.linspace(0, 100, 6)
degradation = np.exp(-0.02 * t_axis)
signal_integrity = 1.0 - (0.05 * np.random.rand(6) + (1 - degradation) * 0.1)
latency = 5.0 + (1 - degradation) * 2.0  # Domain shift simulation
accuracy = 94.8 * degradation # System efficiency < 95%

# Manual table formatting
header = f"{'Time_ms':<10} | {'Degradation':<12} | {'Signal':<10} | {'Latency':<10} | {'Accuracy':<10}"
print(header)
print("-" * len(header))
for i in range(len(t_axis)):
    print(f"{t_axis[i]:<10.1f} | {degradation[i]:<12.4f} | {signal_integrity[i]:<10.4f} | {latency[i]:<10.4f} | {accuracy[i]:<10.2f}")

# SNN Setup for adaptive learning
# Using numpy target to avoid C++ compiler dependency issues in restricted environments
prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - (-70*mV)))/tau : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
run(10*ms)
print(f"\nSimulation complete. Final membrane potential mean: {np.mean(group.v):.2f}")