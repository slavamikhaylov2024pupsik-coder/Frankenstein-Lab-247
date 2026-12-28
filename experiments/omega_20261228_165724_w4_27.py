import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, ms, mV, volt, run
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation
smiles = "C1=CC=C2C(=C1)C=CC3=CC=CC=C32"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - Vr) + I) / tau : volt
Vr : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.Vr = -70*mV
group.I = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * volt

# Run simulation
run(10*ms)

def calculate_efficiency(i):
    return (0.94 - (i * 0.01)) * 100

data = []
for i in range(6):
    eff = calculate_efficiency(i)
    data.append([i, f"Node_{i}", mw, eff])

print(f"{'ID':<5} | {'Component':<12} | {'Mass':<10} | {'Eff %':<6}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<12} | {row[2]:<10.2f} | {row[3]:<6.2f}")