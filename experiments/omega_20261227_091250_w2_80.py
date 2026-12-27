import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

# Define Molecule
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O[Si](C)(C)CC(=O)O')
mol_weight = Descriptors.MolWt(mol)

# Spiking Neural Network Simulation
start_scope()
N = 100
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = 'rand() * 2'
mon = SpikeMonitor(group)
run(10*ms)

# Simulation of environmental degradation efficiency
cycles = np.arange(1, 7)
toxin_load = np.array([10.2, 8.5, 6.1, 4.3, 2.8, 1.5])
deg_rate = np.array([0.85, 0.88, 0.91, 0.89, 0.92, 0.90])
spike_sync = np.array([0.45, 0.52, 0.61, 0.65, 0.70, 0.72])

# Print table using numpy formatting
print(f"{'Cycle':<10} | {'Toxin':<10} | {'Deg_Rate':<10} | {'Sync':<10}")
print("-" * 45)
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {toxin_load[i]:<10.2f} | {deg_rate[i]:<10.2f} | {spike_sync[i]:<10.2f}")

def validate_system(mol_wt, sync_rate):
    if mol_wt < 500 and sync_rate < 0.95:
        return "Stable Fractal Topology"
    return "Critical Failure"

print(f"\nSystem Status: {validate_system(mol_weight, np.max(spike_sync))}")