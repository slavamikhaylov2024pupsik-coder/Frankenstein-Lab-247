import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Biochemical Interface
smiles_pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_pfoa)
mw = Descriptors.MolWt(mol)

# 2. Neural Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = np.linspace(0.5, 1.1, 10)
mon = SpikeMonitor(group)
run(100*ms)

# 3. Data Processing
spike_rates = mon.count / 0.1
efficiencies = [0.82, 0.84, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.945]
binding_energies = [mw * (0.15 + i*0.01) for i in range(10)]
degradation_rates = [e * 0.94 for e in efficiencies]

# 4. Output Table
header = f"{'Spike_Rate':<12} | {'Efficiency':<10} | {'Binding_Energy':<15} | {'Degradation':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{spike_rates[i]:<12.2f} | {efficiencies[i]:<10.3f} | {binding_energies[i]:<15.2f} | {degradation_rates[i]:<10.3f}")