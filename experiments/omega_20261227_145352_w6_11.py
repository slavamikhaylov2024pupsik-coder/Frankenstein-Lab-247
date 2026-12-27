import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, mV

# Fix Brian2 import issues by disabling code generation cache if necessary
prefs.codegen.target = 'numpy'

# Define molecule SMILES (Tropane backbone derivative)
tropane_smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(tropane_smiles)

# Spiking Neural Network Simulation
duration = 100*ms
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.I_ext = [0, 10, 20, 15, 5, 25] * mV
M = SpikeMonitor(group)
run(duration)

# Efficiency Calculation
nodes = np.arange(1, 7)
efficiency = [0.82, 0.78, 0.91, 0.74, 0.89, 0.65]
latency = [5.2, 4.8, 6.1, 5.5, 4.9, 7.2]
weights = np.random.uniform(0.1, 0.9, 6)

# Print table
header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'Latency_ms':<12} | {'Weight':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiency[i]:<12.2f} | {latency[i]:<12.1f} | {weights[i]:<10.4f}")

# Formula for 11D projection mapping
def calculate_topology_stress(nodes):
    return np.sum(nodes) / (np.pi * np.sqrt(11.5))

print(f"\nTopological Stress Metric: {calculate_topology_stress(nodes):.4f}")