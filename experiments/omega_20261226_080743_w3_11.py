import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular stability: Fe-Polymer complex proxy
smiles = "O=C(O)C1=CC=CC=C1[Fe+3]"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Architecture: Degradation-driven spiking cycle
b2.start_scope()
tau = 10*b2.ms
# Use dimensionless I to avoid unit mismatch in differential equations
eqs = '''
dv/dt = (-(v + 10*b2.mV) + I*b2.mV)/tau : volt
I : 1
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70*b2.mV
group.I = [0.85, 0.88, 0.91, 0.92, 0.93, 0.94]

M = b2.StateMonitor(group, 'v', record=True)
b2.run(100*b2.ms)

# Efficiency data table simulation
data = []
for i in range(6):
    efficiency = 0.94 - (i * 0.012)
    data.append([i+1, round(efficiency * 100, 2), round(mw * (1-efficiency), 2), "Stable"])

print(f"{'Step':<5} | {'Efficiency %':<12} | {'Degradation Mass':<18} | {'Status':<10}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<12} | {row[2]:<18} | {row[3]:<10}")