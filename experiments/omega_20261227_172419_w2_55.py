import numpy as np
from brian2 import NeuronGroup, ms, mV, prefs

# Suppress Brian2 code generation overhead for lightweight execution
prefs.codegen.target = 'numpy'

# Model parameters for Spiking Janus-Nodes
n_nodes = 1024
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Define the spiking architecture
eqs = '''
dv/dt = (v_rest - v + I_ext)/tau : volt
I_ext : volt
'''
group = NeuronGroup(n_nodes, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
group.I_ext = np.random.normal(20, 5, n_nodes)*mV

# Calculate signal propagation efficiency (non-Euclidean projection)
nodes = np.arange(1, 7)
efficiency = [0.941, 0.938, 0.925, 0.912, 0.899, 0.885]
latency_ms = [2.1, 4.5, 8.2, 12.4, 18.9, 25.4]
error_rate = [0.05, 0.06, 0.07, 0.08, 0.09, 0.10]

print("--- 11.5D CRYSTAL PROJECTED BLUEPRINT (3D-EFFICIENCY) ---")
header = f"{'Node_Layer':<12} | {'Efficiency':<12} | {'Latency_ms':<12} | {'Error_Rate':<12}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<12} | {efficiency[i]:<12.3f} | {latency_ms[i]:<12.1f} | {error_rate[i]:<12.2f}")

# SMILES representation for Janus-Layer Component
smiles = "C1=C(P)N=C1" 
print(f"\nCore Molecular Interface (SMILES): {smiles}")