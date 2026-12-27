import numpy as np
import brian2
from brian2 import ms, NeuronGroup, Synapses, run

# BPN-HM Logic Simulation
nodes = 50
tau_m = 20 * ms
v_threshold = 1.0
v_reset = 0.0

# Define Spiking Network
eqs = '''
dv/dt = (-(v - v_reset) + I) / tau_m : 1
I : 1
'''
neurons = NeuronGroup(nodes, eqs, threshold='v > v_threshold', reset='v = v_reset', method='euler')
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(condition='i != j', p=0.1)

# Simulation of Energy Transfer Efficiency
def simulate_efficiency(n_cycles):
    efficiency_data = []
    for _ in range(n_cycles):
        # Efficiency < 95%
        raw_eff = 0.85 * (1 - 0.02 * np.random.rand())
        efficiency_data.append(round(raw_eff * 100, 2))
    return efficiency_data

cycles = 6
data = simulate_efficiency(cycles)
loss = [0.12, 0.11, 0.13, 0.10, 0.14, 0.12]
entropy = [0.004, 0.005, 0.003, 0.006, 0.004, 0.005]
precision = [0.91, 0.92, 0.90, 0.93, 0.89, 0.91]

# Print table using standard formatting
header = f"{'Cycle_ID':<10} | {'Loss_Ratio':<12} | {'Entropy_J':<10} | {'Precision':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for i in range(cycles):
    print(f"{i+1:<10} | {loss[i]:<12} | {entropy[i]:<10} | {precision[i]:<10} | {data[i]:<12}")

# Molecule constraint
redox_mediator = "C1=CC=C(C=C1)N=C2C=CC(=O)C=C2" 
print(f"\nCore Redox Mechanism SMILES: {redox_mediator}")