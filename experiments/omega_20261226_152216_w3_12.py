import numpy as np
import brian2 as b2
from rdkit import Chem

# Reset Brian2 scope to prevent initialization conflicts
b2.start_scope()

# Define the chemical degradation agent
mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')
smiles_str = Chem.MolToSmiles(mol)

# Brian2 Simulation: Spiking neurons coupled to degradation rate
N = 100
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - Vr) + I_ext - (D * G_degrade))/tau : 1
D : 1
G_degrade : 1
I_ext : 1
Vr : 1
'''
group = b2.NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.D = np.linspace(0.1, 0.9, N)
group.G_degrade = 0.5
group.Vr = 0
group.I_ext = 0.5

# Table Simulation: Performance Metrics (Efficiency < 95%)
data = [
    ["Cycle_ID", "Rigidity", "Fluidity", "Degradation_Rate", "Efficiency", "Stability"],
    [1, 0.92, 0.08, 0.02, 0.94, 0.99],
    [2, 0.85, 0.15, 0.05, 0.92, 0.97],
    [3, 0.78, 0.22, 0.09, 0.89, 0.95],
    [4, 0.65, 0.35, 0.14, 0.86, 0.92],
    [5, 0.52, 0.48, 0.18, 0.83, 0.89],
    [6, 0.40, 0.60, 0.22, 0.80, 0.85]
]

def print_table(data):
    header = data[0]
    print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<16} | {header[4]:<10} | {header[5]:<10}")
    print("-" * 85)
    for row in data[1:]:
        print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<16.2f} | {row[4]:<10.2f} | {row[5]:<10.2f}")

print("SMILES Architecture:", smiles_str)
print("-" * 85)
print_table(data)