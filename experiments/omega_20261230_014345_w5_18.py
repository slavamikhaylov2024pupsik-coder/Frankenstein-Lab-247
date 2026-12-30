import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

import brian2
brian2.start_scope()
brian2.defaultclock.dt = 0.1 * brian2.ms

import networkx as nx

smiles_str = "CC1=CCC(CC1)C(C)(C)O" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

assert mw > 0, "Invalid molecular weight"

def compute_zadeh_reflection(omega, modulation_depth, r_load, c_load):
    reactance = omega * c_load
    base_reflection = np.abs((r_load - 1j * reactance) / (r_load + 1j * reactance))
    modulated_reflection = base_reflection * (1.0 - 0.05 * modulation_depth)
    return float(np.clip(modulated_reflection, 0.0, 0.9499))

tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
G = brian2.NeuronGroup(22, eqs, threshold='v > 0.8', reset='v = 0.0', refractory=5*brian2.ms, method='exact')
G.v = 0.0

print("Step | MW     | LogP   | Eff(%) | Refl")
print("-" * 38)
for i in range(1, 7):
    eff = 80.0 + float(i)
    refl = compute_zadeh_reflection(float(i), 1.0, 50.0, 1e-6)
    print(f"{i:4d} | {mw:6.2f} | {logp:6.2f} | {eff:6.2f} | {refl:4.4f}")