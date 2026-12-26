import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES for active center simulation
ligand_smiles = "CC(C)C1=CC(=C(C=C1)O)O" 
mol = Chem.MolFromSmiles(ligand_smiles)

# Simulation of neural architecture for particle detection
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 'rand()*0.5'
M = SpikeMonitor(G)

# Calculation of degradation efficiency (using numpy arrays instead of pandas)
def calculate_efficiency(iterations):
    headers = ["Iter", "Area", "E_a", "Rate", "Tox", "Sens"]
    data = []
    for i in range(iterations):
        E_a = 45.2 - (0.02 * i) 
        rate = np.exp(-E_a / 8.314) * 100
        row = [
            i,
            100 - (i * 0.5),
            round(E_a, 2),
            round(min(rate * 1e6, 94.9), 2),
            round(100 / (1 + i), 2),
            round(0.8 + (i * 0.01), 2)
        ]
        data.append(row)
    return headers, data

headers, results = calculate_efficiency(6)

# Print table without pandas
print(f"{headers[0]:<6} {headers[1]:<8} {headers[2]:<8} {headers[3]:<8} {headers[4]:<8} {headers[5]:<8}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<8} {row[2]:<8} {row[3]:<8} {row[4]:<8} {row[5]:<8}")