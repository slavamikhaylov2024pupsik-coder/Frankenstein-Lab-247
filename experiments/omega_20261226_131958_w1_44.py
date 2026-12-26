import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Simulation parameters
duration = 100 * ms
N = 5
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

# Initialize Brian2 group
group = NeuronGroup(N, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3]
mon = StateMonitor(group, 'v', record=True)
run(duration)

# RDKit molecular descriptors
smiles_list = ['CCO', 'c1ccccc1', 'CCN(CC)CC', 'CC(=O)O', 'c1ccncc1']
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    v_avg = np.mean(mon.v[i])
    data.append([smi, mw, logp, v_avg])

# Print table
df = pd.DataFrame(data, columns=['SMILES', 'MolWt', 'LogP', 'Avg_V'])
print(df.to_string(index=False))