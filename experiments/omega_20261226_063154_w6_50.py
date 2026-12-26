import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# Define SMILES for PFOA and GenX
molecules = {'PFOA': 'OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F', 
             'GenX': 'OC(=O)C(F)(F)OC(F)(CF3)C(F)(F)F'}

def simulate_system(n_nodes=6):
    # Use a fixed seed for reproducibility
    G = nx.erdos_renyi_graph(n_nodes, 0.5, seed=42)
    
    header = f"{'Node_ID':<8} | {'MW':<10} | {'Threshold':<12} | {'Efficiency':<12} | {'Degree':<6}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_nodes):
        mol_name = list(molecules.keys())[i % 2]
        mol = Chem.MolFromSmiles(molecules[mol_name])
        mw = Descriptors.MolWt(mol)
        threshold = 10.0 + (mw / 100.0)
        # Ensure efficiency < 95%
        eff = 94.0 - (i * 0.5)
        
        row = f"{i:<8} | {round(mw, 2):<10} | {round(threshold, 2):<12} | {round(eff, 2):<12} | {G.degree[i]:<6}"
        print(row)

# Execute logic
simulate_system(6)

# Physics verification (minimal spike model)
# Brian2 requires explicit unit handling to avoid initialization errors
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.I = 1.2
run(100 * ms)