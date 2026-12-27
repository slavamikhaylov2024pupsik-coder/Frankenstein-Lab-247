import numpy as np
import networkx as nx
from brian2 import *

# Set preference to avoid potential initialization issues in restricted environments
prefs.codegen.target = 'numpy'

# Simulation parameters
duration = 100 * ms
eqs = '''
dv/dt = (I_degradation - v + 10*sin(2*pi*t/ms)) / (10*ms) : 1
I_degradation : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neurons.v = 0.0
neurons.I_degradation = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5])

mon = StateMonitor(neurons, 'v', record=True)
spk = SpikeMonitor(neurons)

run(duration)

# Physical parameters calculation
time_steps = np.linspace(0, 100, 6)
rigidity_modulus = 1e9 * np.exp(-0.02 * time_steps)
fluidity_index = 1.0 - np.exp(-0.02 * time_steps)
degradation_power = 1.5 * np.exp(0.01 * time_steps)
emg_signal_noise = 0.05 * np.random.randn(6)
smg_accuracy = 85.0 - 0.1 * time_steps
system_efficiency = 91.5 - 0.05 * time_steps

# Print table
header = f"{'Step':<5} | {'Rigidity (Pa)':<15} | {'Fluidity':<10} | {'Power (mW)':<12} | {'Noise (V)':<10} | {'Acc (%)':<8} | {'Eff (%)':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{time_steps[i]:5.1f} | {rigidity_modulus[i]:15.2e} | {fluidity_index[i]:10.4f} | {degradation_power[i]:12.3f} | {emg_signal_noise[i]:10.4f} | {smg_accuracy[i]:8.2f} | {system_efficiency[i]:8.2f}")

# Graph analysis
G = nx.DiGraph()
G.add_edge("Rigid", "Degradation", weight=rigidity_modulus[0])
G.add_edge("Degradation", "Generation", weight=degradation_power[-1])
G.add_edge("Generation", "Control", weight=float(len(spk.i)))
G.add_edge("Control", "Rigid", weight=smg_accuracy[-1])

print(f"\nGraph Nodes: {list(G.nodes())}")
print(f"Cycle detected: {not nx.is_directed_acyclic_graph(G)}")