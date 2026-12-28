import numpy as np
import sympy as sp
from rdkit import Chem
from brian2 import *
import networkx as nx

# Define molecular structure of target: PFOA
mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]

# Spiking Neural Network (SNN) Simulation
start_scope()
N = 8
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''
G = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.v = -70*mV
G.v_rest = -70*mV
G.I = [0.1, 0.2, 0.15, 0.3, 0.1, 0.25, 0.1, 0.2]*volt

# Network Topology
G_net = nx.path_graph(N)
adj = nx.to_numpy_array(G_net)

# Simulation
M = StateMonitor(G, 'v', record=True)
run(100*ms)

# Output Results Table
print(f"{'Atom_Idx':<10} | {'Symbol':<10} | {'Voltage_Mean':<15}")
print("-" * 40)
for i in range(N):
    v_mean = np.mean(M.v[i]) / volt
    print(f"{i:<10} | {atoms[i]:<10} | {v_mean:<15.4f}")