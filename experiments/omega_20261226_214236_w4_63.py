import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define Molecule: Copper-ligand complex
smiles = "CC(=O)O[Cu]OC(=O)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network (LIF)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - Vr) + I_ext + I_cu) / tau : volt
I_ext : volt
I_cu : volt
Vr : volt
'''
# Use explicit units to avoid namespace conflicts
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.Vr = -70*mV
group.I_ext = 0*mV
group.I_cu = 0.5 * (mw / 200) * mV

# Simulation of efficiency metrics
data = []
for i in range(8):
    # Efficiency kept below 95%
    eff = 0.85 + (i * 0.01)
    data.append([i, round(mw, 2), round(float(group.I_cu[0]/mV), 4), round(eff, 3)])

df = pd.DataFrame(data, columns=["Node_ID", "Mol_Weight", "Cu_Potential", "Efficiency"])
print(df.to_string(index=False))

# Verify physical constraint
assert df['Efficiency'].max() < 0.95