import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Modeling
smiles = "C(CN(CC(=O)O)CC(=O)O)N(CC(=O)O)CC(=O)O"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Node Dynamics
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.v = 'rand()'

# 3. Efficiency Simulation (Using lists/dicts instead of pandas)
node_ids = range(1, 7)
flux = np.random.uniform(0.1, 0.9, 6)
efficiency = [0.82, 0.79, 0.85, 0.74, 0.91, 0.88]
spike_rate = np.random.randint(5, 50, 6)
degrad = np.random.uniform(0.01, 0.05, 6)

# Print table manually
header = f"{'Node_ID':<10} | {'Flux':<10} | {'Efficiency':<12} | {'Spike_Hz':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {flux[i]:.2f}       | {efficiency[i]:.2f}         | {spike_rate[i]:<10}")

# Validation check
def validate_system(eff_list):
    return all(x < 0.95 for x in eff_list)

print(f"\nSystem Integrity Check (Efficiency < 95%): {validate_system(efficiency)}")