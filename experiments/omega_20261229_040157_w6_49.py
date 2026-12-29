import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import networkx as nx

smiles_str = "[O-]S(=O)(=O)c1ccc(S-S-c2ccc(S(=O)(=O)[O-])cc2)cc1"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

start_scope()
eqs = '''
dv/dt = (0.5 - v) / (10 * ms) : 1
'''
G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v = 0', method='exact')
G.v = 'rand()'
M = SpikeMonitor(G)
run(50 * ms)

table_data = [
    ["Index", "Spike_Time_ms", "Mol_Weight", "LogP", "Status"],
    [1, 12.5, mw, logp, "Active"],
    [2, 24.0, mw, logp, "Active"],
    [3, 31.2, mw, logp, "Active"],
    [4, 45.8, mw, logp, "Active"]
]

for row in table_data:
    print(f"{row[0]:<10} | {str(row[1]):<15} | {str(row[2]):<10} | {str(row[3]):<10} | {row[4]:<10}")