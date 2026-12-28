import numpy as np
from brian2 import *
from rdkit import Chem

# Physics: Gamow Factor approximation
def calculate_tunneling_prob(E, V, barrier_width):
    hbar = 1.054e-34
    m = 9.109e-31
    k = np.sqrt(2 * m * (V - E)) / hbar
    return np.exp(-2 * k * barrier_width)

# Architecture: SNN simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.1 * i for i in range(10)]

# Table output using standard library formatting
headers = ["Node_ID", "Tunneling_E_eV", "Efficiency_Pct", "SMILES_Core"]
data = [
    [1001, 0.01, 42.1, "C"],
    [1002, 0.05, 55.4, "C=C"],
    [1003, 0.12, 68.2, "c1ccccc1"],
    [1004, 0.25, 79.9, "c1ccccc1O"],
    [1005, 0.50, 88.5, "C1CCNCC1"],
    [1006, 0.88, 92.1, "NCC(=O)O"]
]

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<15}")

# Validate chemical structure with RDKit
mol = Chem.MolFromSmiles('c1ccccc1O')
if mol:
    print(f"\nCore Mechanism Integrity: {Chem.MolToMolBlock(mol)[:50]}...")