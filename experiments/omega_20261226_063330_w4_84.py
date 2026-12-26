import numpy as np
from brian2 import *

# Parameters
t_steps = 100
degradation_rate = 0.015
recovery_efficiency = 0.82
base_smi = "O=C(NCCS)NCCS"

# Brian2 Spiking Neural Network
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(condition='i != j', p=0.1)
neurons.I = 0.5

# Simulation
state_data = []
for t in range(t_steps):
    run(1*ms)
    v_avg = np.mean(neurons.v)
    degradation = (t * degradation_rate) % 1.0
    recovery = degradation * recovery_efficiency
    net_health = 1.0 - (degradation - recovery)
    state_data.append([t, degradation, recovery, net_health, v_avg])

# Print table manually
header = f"{'Time':<10} | {'Degrad':<10} | {'Recov':<10} | {'Integrity':<10} | {'Avg_V':<10}"
print(header)
print("-" * len(header))
for row in state_data[::20]:
    print(f"{row[0]:<10.0f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Verification of Stability
integrity_vals = [row[3] for row in state_data]
stability_index = np.std(integrity_vals)
print(f"\nFinal Stability Index: {stability_index:.4f}")
print(f"Molecular Target (SMILES): {base_smi}")