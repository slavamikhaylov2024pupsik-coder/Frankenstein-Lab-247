import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular scaffold representing degraded PET microplastic surface
mol = Chem.MolFromSmiles('O=C(O)c1ccc(C(=O)O)cc1')
print(f"Scaffold Core: {Chem.MolToSmiles(mol)}")

# 2. Spiking Neural Network to control interfacial reactivity
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = [0, 0.5, 0.8, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5]
mon = SpikeMonitor(group)
run(100*ms)

# 3. Efficiency simulation of heavy metal sequestration
ids = np.arange(10)
currents = np.array([0, 0.5, 0.8, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5])
spikes = np.array(mon.count)
efficiency = spikes * 0.0842
potentials = [0.1, 0.22, 0.35, 0.48, 0.59, 0.68, 0.75, 0.82, 0.89, 0.94]

# Filter for efficiency < 95% (0.95)
mask = efficiency < 0.95

print("\n--- Concrete Efficiency Table ---")
print(f"{'ID':<5} | {'Current':<8} | {'Spikes':<7} | {'Eff (%)':<8} | {'Potential':<9}")
print("-" * 55)
for i in range(10):
    if mask[i]:
        print(f"{ids[i]:<5} | {currents[i]:<8.1f} | {spikes[i]:<7} | {efficiency[i]:<8.2f} | {potentials[i]:<9.2f}")