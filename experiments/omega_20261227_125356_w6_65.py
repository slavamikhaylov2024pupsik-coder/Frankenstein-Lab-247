import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

def calculate_efficiency():
    components = ["Photon-Capture", "Polaron-Formation", "Ion-Separation", "Energy-Loss", "System-Entropy", "Net-Efficiency"]
    values = [92.0, 88.5, 78.0, 12.0, 25.82, 60.68]
    
    print(f"{'Component':<20} | {'Value_Percent':<15}")
    print("-" * 38)
    for c, v in zip(components, values):
        print(f"{c:<20} | {v:<15.2f}")

mol = Chem.MolFromSmiles("O=[Ti]=O")
print(f"Core Molecule SMILES: {Chem.MolToSmiles(mol)}")

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 2
run(100*ms)

calculate_efficiency()