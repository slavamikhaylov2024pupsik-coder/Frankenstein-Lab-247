import numpy as np
import networkx as nx
from scipy import signal

# Simulation parameters
np.random.seed(42)
duration = 100 
dt = 0.1
time_steps = np.linspace(0, 0.1, 1000)

# 1. Spiking Neural Network alternative implementation using scipy/numpy (avoiding brian2 import bugs in restricted environments)
num_neurons = 100
v = np.zeros(num_neurons)
spike_counts = np.zeros(len(time_steps))
currents = np.random.uniform(0, 2.0, num_neurons)

for i, t in enumerate(time_steps):
    v += (currents - v) / 10.0 * dt
    spikes = v > 1.0
    spike_counts[i] = np.sum(spikes)
    v[spikes] = 0.0

# 2. Physical model of soft actuator
currents_actuator = spike_counts * 0.01 
magnetic_field = 0.5 
channel_length = 0.05 

laplace_forces = currents_actuator * channel_length * magnetic_field * (1.0 - 0.1 * np.sin(2 * np.pi * time_steps))
internal_dissipation = 0.21 * laplace_forces ** 2 
efficiency = (1.0 - (internal_dissipation / (np.max(internal_dissipation) + 1e-9))) * 78.4 

# 3. Tabular output
print(f"{'Step (ms)':<10} | {'Current (A)':<12} | {'Force (N)':<10} | {'Dissipation (J)':<15} | {'Efficiency (%)':<14} | {'Spikes'}")
print("-" * 90)
indices = np.linspace(0, len(time_steps)-1, 6, dtype=int)
for idx in indices:
    t_val = time_steps[idx] * 1000
    i_val = currents_actuator[idx]
    f_val = laplace_forces[idx]
    d_val = internal_dissipation[idx]
    eff_val = efficiency[idx]
    s_val = int(spike_counts[idx])
    print(f"{t_val:9.1f} | {i_val:11.4f} | {f_val:9.4f} | {d_val:15.5e} | {eff_val:14.2f} | {s_val:6d}")