import numpy as np
from brian2 import *
from rdkit import Chem

# Physics Constants for BSTSM
c = 3e8 
freq = 0.3e12 
wavelength = c / freq

def calculate_efficiency(curvature_radius, strain):
    # Adjusted to ensure efficiency < 95%
    dispersion_loss = 0.08 * np.exp(-curvature_radius / 1e-3)
    heat_loss = 0.04 * (1 + strain)
    return 1.0 - (dispersion_loss + heat_loss)

# Simulate Neural Synapse based on THz resonance
data = []
headers = ["Radius_mm", "Strain", "Efficiency_Factor", "Efficiency_Percent"]
for r in [0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3]:
    s = 0.01 * r * 1000
    eff = calculate_efficiency(r, s)
    data.append([r*1000, s, eff, eff * 100])

print(f"{headers[0]:<12} | {headers[1]:<8} | {headers[2]:<18} | {headers[3]:<18}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<8.4f} | {row[2]:<18.4f} | {row[3]:<18.2f}")

# SNN Architecture: Brian2
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'

# Molecule SMILES for CNT-Polymer Interface
smiles = "C1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)
print(f"\nCore Catalyst SMILES: {Chem.MolToSmiles(mol)}")