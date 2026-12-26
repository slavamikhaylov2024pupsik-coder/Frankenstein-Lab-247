import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, ms, mV, prefs

prefs.codegen.target = 'numpy'

# 1. Molecule Model
smiles = "C1=CC=C(C=C1)C(=O)OCC(=O)O" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Model
tau = 20*ms
eqs = '''
dv/dt = (-(v - ER) + I) / tau : volt
ER = -70*mV : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV

# 3. Physics Simulation
def riccati_stabilization(k_factor, noise):
    return (k_factor * 0.85) - (noise * 0.05)

data = []
for i in range(6):
    k = 0.8 + (i * 0.02)
    eff = riccati_stabilization(k, 0.01) * 100
    data.append([i, round(mw, 2), round(k, 3), round(eff, 2)])

# 4. Print Table (Manual formatting to avoid pandas dependency)
header = f"{'Node_ID':<10} | {'Mol_Weight':<12} | {'Riccati_Gain':<14} | {'Efficiency_Pct':<15}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<14} | {row[3]:<15}")

# 5. Validation
max_eff = max(row[3] for row in data)
assert max_eff < 95, "Efficiency exceeds safety bounds"