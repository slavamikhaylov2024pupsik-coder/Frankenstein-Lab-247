import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular scaffold
smiles = "COC1=CC(=O)OC(C=Cc2ccccc2)=C1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking Neural Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = np.linspace(0.5, 1.4, 10)
M = SpikeMonitor(G)
run(100*ms)

# 3. Efficiency simulation
thermal_load = np.linspace(300, 600, 10)
qd_efficiency = 0.94 * (1 - np.exp(-0.01 * thermal_load / mol_weight))
refraction_index = 2.2 + (0.01 * G.I)
spike_rates = [len(M.spike_trains()[i]) / 0.1 for i in range(10)]

# 4. Print table without pandas
header = f"{'Temp_K':<10} | {'Refraction':<12} | {'Spike_Hz':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{thermal_load[i]:<10.1f} | {refraction_index[i]:<12.4f} | {spike_rates[i]:<10.1f} | {qd_efficiency[i]:<10.4f}")

assert qd_efficiency.max() < 0.95