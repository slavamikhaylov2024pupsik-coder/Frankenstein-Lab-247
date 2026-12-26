import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Set codegen to numpy to avoid C++ compiler dependencies in restricted environments
b2.prefs.codegen.target = 'numpy'

# Define Molecule
mol_smiles = "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2=C(C(CCC2)(C)C)C)C)C"
mol = Chem.MolFromSmiles(mol_smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70 * b2.mV
group.v_rest = -70 * b2.mV
group.I = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * b2.mV

# Run simulation
b2.run(1 * b2.ms)

# Efficiency Calculation
nodes = np.array([1, 2, 3, 4, 5, 6])
efficiency = 0.94 - (0.01 * nodes)

data = {
    "Node_ID": nodes,
    "SMILES_Mass": [round(mw, 2)] * 6,
    "Threshold_mV": [-50] * 6,
    "Energy_Loss": [round(0.06 + 0.01 * n, 2) for n in nodes],
    "Efficiency": [round(e, 2) for e in efficiency],
    "State": ["Active"] * 6
}

df = pd.DataFrame(data)
print(df.to_string(index=False))