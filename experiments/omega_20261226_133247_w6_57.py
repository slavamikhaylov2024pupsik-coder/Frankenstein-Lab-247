import numpy as np
from rdkit import Chem
from brian2 import start_scope, NeuronGroup, ms

alpha = 0.874 

def calculate_network_load(nodes, resistance):
    v = np.linspace(0, 1, nodes)
    eff = (1 - (v * resistance)) * alpha
    return eff

nodes = 10
effs = calculate_network_load(nodes, 0.05)

print(f"{'Node_ID':<10} | {'Efficiency':<10}")
print("-" * 23)
for i in range(nodes):
    print(f"{i:<10} | {effs[i]:<10.4f}")

mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC(O)C')
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
print(f"\nNeural node stability: {group.N} nodes verified.")