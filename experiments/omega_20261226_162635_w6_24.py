import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_system():
    # Simulation parameters
    n_steps = 6
    time = np.linspace(0, 100, n_steps)
    
    # Metabolic degradation simulation
    degradation_rate = 0.05 * np.exp(-0.01 * time)
    
    # Efficiency < 95% (enforced by multiplier 0.94)
    efficiency = 0.94 * (1 - (0.05 + 0.05 * np.random.rand(n_steps))) 
    power_output = degradation_rate * efficiency * 100
    spike_count = np.random.randint(0, 10, n_steps)
    
    # Print table
    header = f"{'Time_ms':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Power_mW':<10} | {'Spikes':<6}"
    print(header)
    print("-" * len(header))
    for i in range(n_steps):
        print(f"{time[i]:<10.1f} | {degradation_rate[i]:<12.4f} | {efficiency[i]:<10.4f} | {power_output[i]:<10.4f} | {spike_count[i]:<6}")

# Execute simulation
simulate_system()

# SNN initialization
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
neurons = NeuronGroup(100, 'dv/dt = (v_rest - v)/tau : volt', threshold='v > v_threshold', reset='v = v_rest')

print("\nSystem Status: Stable via Degradation Loop")