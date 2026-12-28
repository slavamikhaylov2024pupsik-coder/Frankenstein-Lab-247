import numpy as np
import networkx as nx
import scipy.linalg as la
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

prefs.codegen.target = 'numpy'

smiles_list = [
    "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "C(C(=O)O)(F)(F)OC(F)(F)C(F)(F)F",
    "C(C(C(C(F)(F)F)(F)F)(F)F)(F)(F)S(=O)(=O)O"
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols if m is not None]

start_scope()
n_neurons = 10
tau = 20*ms
eqs = 'dv/dt = (1.3 - v) / tau : 1'
group = NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0.2', method='exact')
group.v = 'rand()'
mon = StateMonitor(group, 'v', record=True)
run(40*ms)

G = nx.watts_strogatz_graph(n_neurons, 4, 0.2)
laplacian = nx.laplacian_matrix(G).toarray()
e_vals = la.eigvalsh(laplacian)

x = sp.Symbol('x')
expr = sp.series(sp.cos(x), x, 0, 5)

print(f"{'Node':<5} | {'MolWt':<8} | {'V_Mean':<10} | {'Degree':<6} | {'Efficiency %':<10}")
print("-" * 55)
for i in range(n_neurons):
    mw = mw_vals[i % len(mw_vals)]
    v_mean = float(np.mean(mon.v[i]))
    deg = G.degree(i)
    eff = 78.0 + (v_mean * 10.0) + (deg * 0.3)
    if eff >= 95.0:
        eff = 94.92
    print(f"{i:<5} | {mw:<8.2f} | {v_mean:<10.4f} | {deg:<6} | {eff:<10.2f}")

print("-" * 55)
print(f"Algebraic Connectivity: {e_vals[1]:.4f}")
print(f"SymPy Cosine Series: {expr}")