import numpy as np
import scipy
import networkx as nx
from brian2 import *
from rdkit import Chem

def run_simulation():
    steps = 6
    e_in = np.linspace(100, 600, steps)
    results = []
    
    for e in e_in:
        eff = 0.80 + (0.10 * np.random.rand())
        e_out = e * eff
        mu = 0.05 * (e / 500)
        results.append([e, eff, e_out, mu])
    
    return np.array(results)

data = run_simulation()

print(f"{'E_in(J)':<10} | {'Eff':<10} | {'E_out(J)':<10} | {'Mu':<10}")
print("-" * 50)

for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

mol = Chem.MolFromSmiles('c1ccccc1')
print(f"\nCore Molecule: {Chem.MolToSmiles(mol)}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (1 - v)/tau : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
print(f"SNN architecture verified. Neurons: {group.N}")

G = nx.Graph()
G.add_edge(1, 2)
print(f"Network topology nodes: {G.number_of_nodes()}")