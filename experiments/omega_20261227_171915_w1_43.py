import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_core = "CN(C)C(=O)c1ccc(cc1)N"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
degrees = dict(G.degree())

duration = 10 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(5, eqs, method='exact')
group.v = 0
group.I = 'i'
run(duration)

results = [
    ("Molecule", "MW", "LogP", "Degree", "Membrane_V"),
    ("Core", f"{mw:.2f}", f"{logp:.2f}", str(degrees[0]), f"{group.v[0]:.2f}"),
    ("Analogue 1", f"{mw+14:.2f}", f"{logp+0.2:.2f}", str(degrees[1]), f"{group.v[1]:.2f}"),
    ("Analogue 2", f"{mw+28:.2f}", f"{logp+0.4:.2f}", str(degrees[2]), f"{group.v[2]:.2f}"),
    ("Analogue 3", f"{mw+42:.2f}", f"{logp+0.6:.2f}", str(degrees[3]), f"{group.v[3]:.2f}")
]

for row in results:
    print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")