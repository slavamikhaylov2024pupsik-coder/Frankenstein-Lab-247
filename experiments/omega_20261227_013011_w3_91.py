import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx
from brian2 import *

# 1. Molecular Validation & Generation
smiles_list = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC"]
mols = [Chem.MolFromToSmiles(s) if hasattr(Chem, 'MolFromToSmiles') else Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in mols if m is not None]

# 2. Network Topology & Symbolic Math
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
deg_centrality = nx.degree_centrality(G)
avg_deg = np.mean(list(deg_centrality.values()))

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x)
derivative = sp.diff(expr, x)

# 3. Neural Simulation (Brian2)
default_start()
eqs = '''
dv/dt = (2 - v) / (10*ms) : 1
'''
group = NeuronGroup(5, eqs, method='exact')
group.v = 1
run(10 * ms)
voltages = np.array(group.v)

# 4. Signal Processing (SciPy & NumPy)
t = np.linspace(0, 1, 100)
sig = np.sin(2 * np.pi * 5 * t)
b, a = signal.butter(3, 0.1)
filtered_sig = signal.filtfilt(b, a, sig)

# 5. Output Generation (>= 5 rows table)
print("Metric | Value | Description")
print("-" * 40)
print(f"Avg MolWt | {np.mean(mw_list):.2f} | RDKit descriptor mean")
print(f"Graph Deg | {avg_deg:.2f} | NetworkX avg centrality")
print(f"Symb Diff | {str(derivative)[:15]} | SymPy derivative")
print(f"Brian V   | {np.mean(voltages):.2f} | Mean neuron voltage")
print(f"Sig Filt  | {np.mean(filtered_sig):.2f} | SciPy filter mean")