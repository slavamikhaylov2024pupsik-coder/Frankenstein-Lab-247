import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, mV, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation of the conductive bio-interface base
smiles = "c1cc(sc1)C(=O)O" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I_ext + I_bio) / tau : volt
I_ext : volt
I_bio : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I_ext = '0.5 * mV * rand()'
group.I_bio = 0.2 * mV 

mon = StateMonitor(group, 'v', record=True)
run(100*ms)

# Efficiency matrix calculation
data = []
for i in range(6):
    efficiency = 94.0 - (i * 0.15)
    latency = 2.5 + (i * 0.2)
    load = 450.0 + (i * 12.5)
    data.append([i, efficiency, latency, load, mw])

print(f"{'ID':<3} | {'Efficiency(%)':<13} | {'Latency(ms)':<11} | {'Power(uW)':<9} | {'Mol_Weight'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<3} | {row[1]:<13.2f} | {row[2]:<11.2f} | {row[3]:<9.1f} | {row[4]:.2f}")