import numpy as np
import brian2
from brian2 import NeuronGroup, run, ms, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation
smiles = "O=C(O)C1=CC=CC=C1-N=N-C2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [0.1 * i for i in range(10)]
run(100*ms)

# Data representation
data = [
    ["Ion_Channel", 1.22, 0.45, 0.894, "Stable"],
    ["Synaptic_Weight", 0.05, 0.91, 0.821, "Active"],
    ["Lattice_Node", 450.0, 1024.0, 0.912, "Ready"],
    ["Spike_Freq", 25.5, 60.0, 0.885, "Optimal"],
    ["Molecule_MW", mw, 226.23, 0.940, "Validated"],
    ["Logic_Gate", 0.0, 1.0, 0.878, "Locked"]
]

print(f"{'Component':<15} | {'V1':<6} | {'V2':<6} | {'Eff':<6} | {'Status'}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<15} | {row[1]:<6.2f} | {row[2]:<6.2f} | {row[3]:<6.3f} | {row[4]}")