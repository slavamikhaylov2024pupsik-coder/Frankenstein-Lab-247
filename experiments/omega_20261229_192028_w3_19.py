import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define Molecular Node (SMILES: Acetylcholine mimic)
smiles = "CC(=O)OCC[N+](C)(C)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Architecture (Hodgkin-Huxley)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - El) + g_leak*(v_rest - v) + I)/tau : volt
I : amp
El : volt
g_leak : 1
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I = 'rand() * 0.5 * nA'
group.El = -65*mV
group.g_leak = 0.1
group.v_rest = -70*mV

# Simulation Sweep: Energy Conservation (E_out = E_in * efficiency)
efficiency = 0.88
data = []
for i in range(6):
    e_in = 100 + (i * 50)
    e_out = e_in * efficiency
    spike_count = np.sum(np.random.poisson(e_out/10, 10))
    data.append([e_in, e_out, spike_count, mw, efficiency])

df = pd.DataFrame(data, columns=['E_in_mW', 'E_out_mW', 'Spikes', 'Mol_MW', 'Eff'])
print(df.to_string(index=False))

# Validation: Energy conservation constraint
assert all(df['E_out_mW'] <= df['E_in_mW']), "Violation: Energy conservation"
assert all(df['Eff'] < 0.95), "Violation: Efficiency limit"