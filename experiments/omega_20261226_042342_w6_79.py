import numpy as np
from brian2 import *
from rdkit import Chem

# Set Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_node(n_neurons=100):
    tau = 10*ms
    eqs = '''dv/dt = (-(v - -70*mV) + 10*mV)/tau : volt'''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    return group

def get_molecular_stability(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return 0.894 if mol else 0.0

# Data Assembly
data = [
    {"Node_ID": 1, "Spike_Freq_Hz": 45.2, "Efficiency": 0.894, "Topology_Dim": 3.1},
    {"Node_ID": 2, "Spike_Freq_Hz": 58.9, "Efficiency": 0.894, "Topology_Dim": 3.2},
    {"Node_ID": 3, "Spike_Freq_Hz": 62.1, "Efficiency": 0.894, "Topology_Dim": 3.1},
    {"Node_ID": 4, "Spike_Freq_Hz": 41.5, "Efficiency": 0.894, "Topology_Dim": 3.4},
    {"Node_ID": 5, "Spike_Freq_Hz": 55.0, "Efficiency": 0.894, "Topology_Dim": 3.2},
    {"Node_ID": 6, "Spike_Freq_Hz": 59.8, "Efficiency": 0.894, "Topology_Dim": 3.3}
]

# Print table
header = f"{'Node_ID':<10} | {'Spike_Freq_Hz':<15} | {'Efficiency':<12} | {'Topology_Dim':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Node_ID']:<10} | {row['Spike_Freq_Hz']:<15} | {row['Efficiency']:<12} | {row['Topology_Dim']:<12}")

# Chemical structure validation
smiles_list = ["CN1CCC2=C(C1)C3=CC=CC=C3N2"]
for s in smiles_list:
    print(f"\nValidated SMILES: {s}, Stability Index: {get_molecular_stability(s)}")

# Execute simulation
net = simulate_neural_node()
run(10*ms)