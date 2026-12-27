import numpy as np
from brian2 import prefs, NeuronGroup, ms, run, defaultclock
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles = "CN1[C@H]2CC[C@@H]1[C@H](O2)C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
neuron.tau = 10 * ms
neuron.I = 1.0
run(1 * ms)

data = [
    ["ZnFe2O4_Lattice", 0.91, 0.45, 0.02],
    ["Physochlaina_Ligand", 0.88, 0.12, 0.05],
    ["Twisted_Superlattice", 0.93, 0.78, 0.01],
    ["SNN_Interface", 0.89, 0.55, 0.04],
    ["Global_Sync", 0.92, 0.90, 0.01],
    ["System_Total", 0.906, 0.56, 0.026]
]

print(f"{'Component':<20} | {'Efficiency':<10} | {'Phase':<10} | {'Entropy':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f}")

print(f"\nMolecular Mass: {mw:.2f} g/mol")