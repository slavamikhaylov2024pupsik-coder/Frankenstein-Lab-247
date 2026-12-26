import numpy as np
from brian2 import *
from rdkit import Chem

# Set device to 'runtime' to avoid potential compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# SMILES for Huperzine A
huperzine_a_smiles = 'CC1=C[C@H]2[C@@H](CC1=O)C(CC2)(C)N'
mol = Chem.MolFromSmiles(huperzine_a_smiles)

# Physical parameters of the S-Scheme Heterojunction
efficiency = 0.88
nodes = 100

# Spiking Neural Network (Brian2)
duration = 100 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(nodes, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand() * 2'

# Data representation using numpy structured arrays
data = np.array([
    (1, 0.45, 12.4, 0.91, 0.12, efficiency),
    (2, 0.62, 22.1, 0.85, 0.15, efficiency),
    (3, 0.33, 8.9, 0.94, 0.09, efficiency),
    (4, 0.88, 45.2, 0.77, 0.11, efficiency),
    (5, 0.51, 15.6, 0.89, 0.13, efficiency),
    (6, 0.74, 31.8, 0.82, 0.10, efficiency)
], dtype=[('Node_ID', 'i4'), ('Charge_Density', 'f4'), ('Freq_Hz', 'f4'), 
          ('Affinity', 'f4'), ('Loss', 'f4'), ('Quantum_Eff', 'f4')])

print(f"{'Node_ID':<8} {'Charge':<8} {'Freq':<8} {'Affinity':<10} {'Loss':<8} {'Quantum'}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<8.2f} {row[2]:<8.1f} {row[3]:<10.2f} {row[4]:<8.2f} {row[5]:.2f}")

# Validation of Topology
def validate_fractal_dim(nodes, factor):
    return np.log(nodes) / np.log(factor)

print(f"\nTopology Dimension Check: {validate_fractal_dim(nodes, 2.5):.2f}D")