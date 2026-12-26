import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, run, ms, start_scope

def calculate_efficiency(aging_rate, regeneration_rate):
    return (aging_rate * 0.85) - (regeneration_rate * 0.25)

data = []
header = ["Cycle_Step", "Degradation_Rate", "Regen_Rate", "Conversion_Eff", "Status", "Ontology"]
print(f"{header[0]:<12} {header[1]:<18} {header[2]:<12} {header[3]:<16} {header[4]:<8} {header[5]}")
print("-" * 90)

for i in range(1, 7):
    aging = 0.9 - (i * 0.05)
    regen = 0.2 + (i * 0.02)
    eff = calculate_efficiency(aging, regen)
    row = [i, aging, regen, eff, "Active", "Stable-Fluid"]
    data.append(row)
    print(f"{row[0]:<12} {row[1]:<18.2f} {row[2]:<12.2f} {row[3]:<16.4f} {row[4]:<8} {row[5]}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'np.random.rand() * 2'
run(10*ms)

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O.C2=CC=C(C=C2)O')
print(f"\nStabilizer SMILES: {Chem.MolToSmiles(mol)}")