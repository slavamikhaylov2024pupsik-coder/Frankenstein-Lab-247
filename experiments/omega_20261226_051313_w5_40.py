import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation
smiles = "CC1=C2C(C3(CCN2C)C=C(C)C(=O)C3)=C(C)C1=O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Architecture (LIF)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - ER) + I_ext) / tau : volt
ER : volt
I_ext : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.ER = -70*mV
group.I_ext = [10, 15, 20, 25, 30, 35]*mV

# 3. Efficiency Calculation
def calculate_efficiency(val):
    return (val / 100) * 0.92

header = f"{'Neuron_ID':<10} | {'Mol_Mass':<10} | {'LogP':<8} | {'Thresh':<8} | {'Eff':<8} | {'State'}"
print(header)
print("-" * 65)

for i in range(6):
    eff = calculate_efficiency(80 + i*2)
    state = "STABLE" if eff < 0.95 else "COLLAPSE"
    print(f"{i:<10} | {round(mw, 2):<10} | {round(logp, 2):<8} | {-50+i:<8} | {round(eff, 4):<8} | {state}")