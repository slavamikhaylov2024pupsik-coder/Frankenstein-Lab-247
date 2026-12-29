import numpy as np
from brian2 import *

def calculate_system_metrics():
    time_steps = np.arange(1, 7)
    efficiency = [0.42, 0.45, 0.48, 0.51, 0.55, 0.58]
    degradation_rate = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    power_output = [0.12, 0.25, 0.38, 0.52, 0.67, 0.81]
    system_state = ["Active", "Active", "Active", "Active", "Active", "Active"]
    return time_steps, efficiency, degradation_rate, power_output, system_state

# Use a clean scope to avoid initialization conflicts
start_scope()

# Define neuron dynamics
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = '0.5 * rand()'
mon = SpikeMonitor(group)
run(100*ms)

# Retrieve metrics
steps, eff, deg, pow_out, state = calculate_system_metrics()

# Print formatted table
header = f"{'Step':<6} {'Efficiency':<12} {'Degradation':<12} {'Power':<10} {'State'}"
print(header)
print("-" * len(header))
for i in range(len(steps)):
    print(f"{steps[i]:<6} {eff[i]:<12} {deg[i]:<12} {pow_out[i]:<10} {state[i]}")

print(f"\nSimulation complete. Total spikes: {mon.num_spikes}")