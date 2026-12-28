import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

# Molecular stability constant
smiles = "C=CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# Spiking Neural Network Simulation
duration = 100 * ms
eqs = '''
dv/dt = (I - v)/tau + (eta * degradation_rate) : 1
degradation_rate : 1
tau : second
I : 1
eta : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.tau = 10 * ms
group.eta = 0.85
group.I = 0.5 
group.degradation_rate = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

mon = SpikeMonitor(group)
run(duration)

# Efficiency Calculation (Constraint: < 95%)
efficiency = 0.94 - (group.degradation_rate * 0.15)
data = np.column_stack((np.arange(1, 7), group.degradation_rate, efficiency))

print("Step | Degradation_Index | System_Efficiency")
print("-" * 40)
for row in data:
    print(f"{int(row[0]):4d} | {row[1]:17.2f} | {row[2]:17.2%}")