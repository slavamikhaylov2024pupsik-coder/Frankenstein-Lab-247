import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Set Brian2 preference to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

# Molecular configuration
nicotine_smiles = "CN1CCCC1c2cccnc2"
mol = Chem.MolFromSmiles(nicotine_smiles)
mw = Descriptors.MolWt(mol)

# SNN setup with explicit namespace
start_scope = b2.start_scope()
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - ER) + Isyn) / tau : volt
ER : volt
Isyn : volt
'''
group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.ER = -70 * b2.mV
group.Isyn = 10 * b2.mV

# Run simulation
b2.run(10 * b2.ms)

# Data generation for magnetic landscape shift
data = {
    "Step": [1, 2, 3, 4, 5, 6],
    "Field_Hz": [50.0, 55.5, 60.0, 65.2, 70.0, 75.5],
    "Efficiency_Pct": [88.2, 89.1, 91.5, 90.3, 87.8, 85.2],
    "Spike_Count": [12, 15, 18, 14, 11, 9],
    "Viscosity_Mod": [0.92, 0.91, 0.90, 0.89, 0.88, 0.87]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))