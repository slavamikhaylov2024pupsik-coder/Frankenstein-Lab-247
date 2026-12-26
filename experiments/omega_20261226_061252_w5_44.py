import numpy as np
from rdkit import Chem
import brian2

# SMILES for active agent
mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')

def calculate_efficiency(degradation_rate, recovery_rate):
    # Efficiency constrained < 95%
    eff = 94.9 * (1 - (degradation_rate / (recovery_rate + 0.1)))
    return max(0, min(94.9, eff))

data = []
header = ["Cycle", "Degradation", "Recovery", "Efficiency"]
data.append(header)

for i in range(1, 7):
    deg = 0.05 * i
    rec = 0.08 * i
    eff = calculate_efficiency(deg, rec)
    data.append([i, round(deg, 2), round(rec, 2), round(eff, 2)])

# Print table
for row in data:
    print(f"{str(row[0]):<8} | {str(row[1]):<12} | {str(row[2]):<10} | {str(row[3]):<10}")

# Brian2 neural control model
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = '0.5 * i'
brian2.run(10 * brian2.ms)