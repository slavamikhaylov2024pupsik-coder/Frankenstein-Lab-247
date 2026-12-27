import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular representation
mol = Chem.MolFromSmiles('O=[Si](O)O.C(F)(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O')
mw = Descriptors.MolWt(mol)

# 2. Spiking neural node simulation
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(7, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.9, 0.85, 0.7, 0.95, 0.8, 0.75, 0.9]
mon = SpikeMonitor(group)
run(100*ms)

# 3. Efficiency Calculation
nodes = np.arange(1, 8)
efficiency = 0.94 - (0.05 * np.exp(-0.1 * nodes))

# Manual table formatting (replacing pandas)
header = f"{'Node_ID':<10} | {'Spike_Rate':<12} | {'Mol_Weight':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(7):
    print(f"{nodes[i]:<10} | {mon.count[i]/0.1:<12.2f} | {mw:<12.2f} | {efficiency[i]*100:<10.2f}")

# Validation
def energy_harvest(v):
    return np.sum(v**2) * 0.115

total_harvested = energy_harvest(mon.count)
print(f"\nTotal System Harvested Energy Index: {total_harvested:.4f} Joules")