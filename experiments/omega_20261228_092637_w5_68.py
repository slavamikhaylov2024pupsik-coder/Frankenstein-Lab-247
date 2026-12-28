import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.stats import norm
import pandas as pd

# Simulation parameters
n_neurons = 10
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

# Initialize Brian2 network
start_scope()
group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = np.random.rand(n_neurons)
mon = StateMonitor(group, 'v', record=True)
run(duration)

# RDKit molecular descriptor calculation
smiles_list = ['CCO', 'c1ccccc1', 'CCN(CC)CC', 'CC(=O)O', 'c1ccncc1']
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    # Combine Brian2 output with RDKit data
    v_avg = np.mean(mon.v[i % n_neurons])
    data.append([smi, mw, logp, v_avg])

# Print table
df = pd.DataFrame(data, columns=['SMILES', 'MolWt', 'LogP', 'Avg_V'])
print(df.to_string(index=False))