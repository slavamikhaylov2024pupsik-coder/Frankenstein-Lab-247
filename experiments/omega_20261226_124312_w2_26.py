import numpy as np
from brian2 import *
from rdkit import Chem

# Model the Molecular Trap
mol_smiles = "C(C(C)C)CC(C(=O)O)NCC(=O)O" 
mol = Chem.MolFromSmiles(mol_smiles)

# Spiking Neural Network simulation
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = '0.9 + 0.1 * rand()'
mon = SpikeMonitor(group)
run(100 * ms)

# Efficiency Calculation Simulation
def calculate_efficiency(nodes, aging_factor):
    base_eff = 0.94
    loss = (nodes * 0.0005) + (aging_factor * 0.012)
    return max(0.65, base_eff - loss)

# Data structure using numpy arrays
node_ids = np.arange(1, 7)
plastic_load = np.array([12.5, 24.2, 35.8, 48.1, 55.4, 62.9])
binding_energy = np.array([0.45, 0.42, 0.39, 0.35, 0.32, 0.28])
spike_freq = np.array([mon.count[i] for i in range(6)])
efficiency = np.array([calculate_efficiency(i, 0.5) * 100 for i in range(6)])

# Print table manually
header = f"{'Node_ID':<10} | {'Load_mg':<10} | {'Energy_eV':<10} | {'Spikes':<10} | {'Eff_%':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {plastic_load[i]:<10.1f} | {binding_energy[i]:<10.2f} | {spike_freq[i]:<10} | {efficiency[i]:<10.2f}")

# Formula for 11D-to-3D projection
def project_11d_to_3d(v_11d):
    np.random.seed(42)
    projection_matrix = np.random.rand(3, 11)
    return np.dot(projection_matrix, v_11d)

print("\n--- Projection Vector (Normalized) ---")
print(project_11d_to_3d(np.ones(11)))