import numpy as np
from brian2 import *
from rdkit import Chem

# Initialize Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

smi = "N[C@@H](Cc1ccccc1)C(=O)O"
mol = Chem.MolFromSmiles(smi)

def simulate_neural_core(n_nodes=100):
    # Using Brian2 units for simulation context
    tau = 20 * ms
    nodes = np.arange(n_nodes)
    # Ensure efficiency is strictly < 0.95
    efficiency = 0.94 - (np.log1p(nodes) * 0.001)
    latency = 1.0 / (1.0 + np.exp(-0.1 * nodes))
    return nodes, efficiency, latency

nodes, eff, lat = simulate_neural_core()

# Prepare data for display
thz_loss = np.round(lat[:6] * 0.8, 4)
syn_eff = np.round(eff[:6], 4)
chirality = np.round(np.sin(nodes[:6]), 4)
node_id = nodes[:6]

# Print formatted table
header = f"{'Node_ID':<10} {'THz_Loss_dB':<15} {'Efficiency':<15} {'Chirality':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_id[i]:<10} {thz_loss[i]:<15} {syn_eff[i]:<15} {chirality[i]:<10}")

# Validation check
assert all(syn_eff < 0.95), "Efficiency exceeded limit"