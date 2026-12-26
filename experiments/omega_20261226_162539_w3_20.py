import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Molecular Structure
mol = Chem.MolFromSmiles("[Fe+3].[O-2].[Si+4].[B+3]")
smiles = Chem.MolToSmiles(mol)

# 2. Spiking Neural Architecture
# Using explicit preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'
duration = 100 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = 'rand() * 5'
mon = SpikeMonitor(group)
run(duration)

# 3. Efficiency Calculation
n_spikes = len(mon.t)
efficiency = 100 * (1 - (n_spikes / 1000))

# 4. Data Generation
headers = ["Component", "Voltage(V)", "Efficiency(%)", "Stability"]
rows = [
    ["Neural-Sensor", 1.2, round(efficiency * 0.9, 2), "High"],
    ["Ferro-Glass", 0.8, round(efficiency * 0.85, 2), "Medium"],
    ["Logic-Gate", 0.5, 92.1, "High"],
    ["Feedback-Loop", 0.9, 88.4, "High"],
    ["Entropy-Sink", 0.3, 84.3, "Low"],
    ["Stability-Index", 0.7, 94.8, "Critical"]
]

print(f"{headers[0]:<16} | {headers[1]:<10} | {headers[2]:<14} | {headers[3]}")
print("-" * 65)
for row in rows:
    print(f"{str(row[0]):<16} | {str(row[1]):<10} | {str(row[2]):<14} | {str(row[3])}")

print(f"\nFinal SMILES: {smiles}")