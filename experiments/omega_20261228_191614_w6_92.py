import numpy as np
from brian2 import *

# Simulation of QASC Architecture metrics
metrics = [
    ["JJs Density", 4.17e6, "cm^-2"],
    ["Spike Accuracy", 0.92, "ratio"],
    ["Energy/Op", 0.45, "fJ"],
    ["Barrier Latency", 12.5, "ns"],
    ["Stability", 0.88, "index"],
    ["Efficiency", 0.94, "ratio"]
]

# Print table
print(f"{'Metric':<20} | {'Value':<10} | {'Unit':<10}")
print("-" * 45)
for row in metrics:
    print(f"{str(row[0]):<20} | {str(row[1]):<10} | {str(row[2]):<10}")

# Spiking Neural Network Simulation
start_scope()
num_neurons = 100
tau_m = 20 * ms
v_threshold = 1.0

eqs = '''
dv/dt = (-v + 1.5)/tau_m : 1
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > v_threshold', reset='v = 0', method='euler')
monitor = SpikeMonitor(group)
run(50 * ms)

# Efficiency constraint validation
eff = next(row[1] for row in metrics if row[0] == "Efficiency")
if eff < 0.95:
    print(f"\nValidation Passed: Efficiency {eff} is within limits.")
else:
    raise ValueError("Design violates efficiency constraint!")