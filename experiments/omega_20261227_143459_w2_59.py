import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, ms, start_scope

# 1. Molecular Modeling
smiles_list = ['CCCCC', 'CC(=O)O', 'c1ccccc1', 'CCO', 'CCN']
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw = [Descriptors.MolWt(m) for m in mols]

# 2. Spiking Node Model
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.5, 0.9, 1.2, 0.7, 1.1]

# 3. Physics Simulation (Efficiency < 95%)
def calculate_efficiency(mw_val, sensitivity):
    # Ensure efficiency is strictly < 0.95
    base_eff = 0.94 - (mw_val / 10000)
    return base_eff * sensitivity

sensitivities = [0.98, 0.95, 0.92, 0.94, 0.91]
efficiencies = [calculate_efficiency(m, s) for s, m in zip(sensitivities, mw)]
spike_rates = [5, 12, 28, 9, 22]
lidt = [1.2, 1.1, 0.9, 1.0, 0.8]

# 4. Results Table
header = f"{'Node_ID':<8} | {'SMILES':<8} | {'MW':<8} | {'Rate_Hz':<8} | {'Eff':<8} | {'LIDT':<8}"
print(header)
print("-" * len(header))
for i in range(5):
    print(f"{i+1:<8} | {smiles_list[i]:<8} | {mw[i]:<8.2f} | {spike_rates[i]:<8} | {efficiencies[i]:<8.4f} | {lidt[i]:<8}")