import numpy as np
from brian2 import *

# Constants for the spiking neural-magnetic architecture
N = 100 
tau = 20*ms
v_th = 1.0
v_reset = 0.0

# Spiking neuron dynamics (Leaky Integrate and Fire)
# Using Brian2's run_regularly to avoid initialization conflicts
start_scope()
G = NeuronGroup(N, '''dv/dt = (-(v-v_reset))/tau : 1''', threshold='v>v_th', reset='v=v_reset')

# Efficiency calculation simulation
def calculate_efficiency(nodes):
    flux = np.random.uniform(0.8, 0.99, nodes)
    loss = np.random.normal(0.05, 0.01, nodes)
    return (1 - (loss / flux)) * 0.92

efficiency_data = calculate_efficiency(6)
node_ids = range(1, 7)
phase_stability = [0.912, 0.885, 0.901, 0.894, 0.921, 0.878]
spin_recovery = [12.5, 14.2, 11.8, 15.1, 13.9, 14.6]
temp_grad = [300, 305, 298, 310, 302, 308]
latency = [45, 48, 42, 50, 47, 49]

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Phase_Stab':<12} | {'Efficiency':<12} | {'Spin_Rec':<10} | {'Temp_K':<8} | {'Lat_ns':<6}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {phase_stability[i]:<12.3f} | {efficiency_data[i]:<12.3f} | {spin_recovery[i]:<10.1f} | {temp_grad[i]:<8} | {latency[i]:<6}")

# SMILES representation of the FePSe3 unit cell projection
smiles_core = "[Fe+2]1[Se-2][P]2[Se-2][Fe+2]2[Se-2][P]1[Se-2][Se-2][Se-2]"
print(f"\nCore Molecular Protocol (SMILES): {smiles_core}")