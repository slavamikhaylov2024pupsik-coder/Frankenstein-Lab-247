import numpy as np
from rdkit import Chem
from brian2 import *

smiles = "N(=O)(=O)[O-].N(=O)(=O)[O-].[NH4+]"
mol = Chem.MolFromSmiles(smiles)

tau = 10*ms
eqs = '''
dv/dt = (-(v - Vr) + I_ext + I_radical)/tau : volt
I_radical : volt
I_ext : volt
Vr : volt
'''

Vr_val = -70 * mV
group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = Vr_val', method='exact')
group.v = -70 * mV
group.Vr = Vr_val
group.I_ext = 15 * mV
group.I_radical = 5 * mV

mon = StateMonitor(group, 'v', record=True)
run(50 * ms)

print("Neuron | Time (ms) | Voltage (mV)")
print("-" * 33)
for i in range(5):
    for j in range(5):
        t_val = mon.t[j] / ms
        v_val = mon.v[i][j] / mV
        print(f"{i:6d} | {t_val:9.1f} | {v_val:12.2f}")