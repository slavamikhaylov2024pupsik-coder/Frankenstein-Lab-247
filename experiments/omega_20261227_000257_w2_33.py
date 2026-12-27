import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# 1. Molecular Validation (SMILES)
smiles_list = ["CC(C(=O)O)C", "CC(=O)O", "CCOC(=O)C=C"]
mw_list = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        mw_list.append(Descriptors.ExactMolWt(mol))
    else:
        mw_list.append(0.0)

# 2. Spiking Neural Network Validation (Brian2)
start_scope()
tau = 10 * ms
eqs = '''
dV/dt = (-V + I_syn) / tau : volt
dI_syn/dt = -I_syn / (5 * ms) : volt
'''
G = NeuronGroup(3, eqs, threshold='V > 10*mV', reset='V = 0*mV', method='exact')
G.V = 0 * mV

# 3. NetworkX and Sympy operations
G_net = nx.complete_graph(3)
x = sp.Symbol('x')
f = sp.sin(x)
f_prime = sp.diff(f, x)

# 4. Results Table
results = []
for i in range(len(smiles_list)):
    results.append([smiles_list[i], mw_list[i], float(G_net.degree(i)), float(i)])

print("SMILES       | MW       | Degree | Index")
print("-" * 42)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<8.2f} | {row[2]:<6.1f} | {row[3]:<5.1f}")