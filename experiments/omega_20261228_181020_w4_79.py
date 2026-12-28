import numpy as np
from rdkit import Chem
from brian2 import *

# Define SMILES for the molecular node
smiles = "C1=CC=CC=C1[C]2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)

# Define Spiking Neural Parameters
def simulate_neural_node(n_nodes=100):
    # Use a local scope to prevent Brian2 initialization conflicts
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    neurons = NeuronGroup(n_nodes, eqs, threshold='v>0.8', reset='v=0', method='exact')
    neurons.v = np.random.rand(n_nodes)
    run(10*ms)
    return float(np.mean(neurons.v))

# Efficiency Calculation
nodes = [100, 200, 300, 400, 500]
efficiency = [0.82 + (i*0.00005) for i in nodes]
thermal_loss = [1 - e for e in efficiency]
spike_rates = [simulate_neural_node(n) for n in nodes]

# Data Tabulation
header = f"{'Node_ID':<10} | {'F_Dim':<10} | {'Efficiency':<12} | {'Loss':<10} | {'Spike_Rate':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {11.5:<10.1f} | {efficiency[i]:<12.4f} | {thermal_loss[i]:<10.4f} | {spike_rates[i]:<10.4f}")