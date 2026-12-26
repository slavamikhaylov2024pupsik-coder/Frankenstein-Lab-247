import numpy as np
from rdkit import Chem
from brian2 import *

# Molecular structure of the organic ligand
smiles = "COC1=C(C=CC2=C1CCN3CC4=C(CCN4C)C(=C23)C(=O)OC)OC"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neural Network for energy flux control
start_scope()
tau = 20*ms
eqs = 'dv/dt = (I - v)/tau : 1'
neurons = NeuronGroup(7, eqs, threshold='v>0.8', reset='v=0', method='euler')
neurons.I = 1.0
run(100*ms)

# Simulation of energy conversion efficiency across 7-fold modes
angles = np.linspace(0, 90, 7)
efficiency = 0.945 * np.exp(-0.01 * (angles - 45)**2)

# Data storage using numpy structured arrays
data = np.array(list(zip(
    range(1, 8),
    angles,
    efficiency,
    np.random.uniform(0.001, 0.005, 7),
    [1200, 1250, 1300, 1350, 1300, 1250, 1200],
    [5.2, 5.1, 5.0, 4.9, 5.0, 5.1, 5.2]
)), dtype=[('Mode', 'i4'), ('Angle', 'f4'), ('Eff', 'f4'), ('Decay', 'f4'), ('Q', 'i4'), ('Entropy', 'f4')])

# Print formatted table
header = f"{'Mode':<6} | {'Angle':<8} | {'Eff':<8} | {'Decay':<8} | {'Q':<6} | {'Entropy':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Mode']:<6} | {row['Angle']:<8.2f} | {row['Eff']:<8.4f} | {row['Decay']:<8.4f} | {row['Q']:<6} | {row['Entropy']:<8.2f}")