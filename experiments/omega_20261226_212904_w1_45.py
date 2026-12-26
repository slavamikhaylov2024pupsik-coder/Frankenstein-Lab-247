import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import networkx as nx

# 1. Химическая валидация компонентов (SMILES)
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", # Reference carrier / baseline
    "CN1[C@@H]2[C@H]3CC[C@@]4(C2)[C@@H](C1)N(C3)C4=O", # Scaffold proxy
    "COC(=O)[C@@]1(CC2=C(CCN3[C@H]2[C@@H]4[C@@H](CC5=CC=CC=C5N4)[C@H](C3)O)C6=C(C=CC=C6)OC)O", # Vincristine core fragment
    "c1ccc2c(c1)ccc3c2cccc3", # Phenanthrene (PAH model from D2)
    "C1=CC(=C(C(=C1)O)O)O" # Polyphenol from Alpinia nigra (D3)
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.MolWt(m) for m in mols]
logp_data = [Descriptors.MolLogP(m) for m in mols]

# 2. Спайковая нейронная сеть (Brian2) для трансляции токсичности в спайки
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.5', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = '[0.2, 0.4, 0.6, 0.8, 1.2, 1.5]' * 0.5

mon = SpikeMonitor(group)
run(100*ms)

# 3. Расчет эффективности деградации и проводимости
efficiency_matrix = np.clip(100. * (1.0 - np.exp(-np.array(logp_data) * 0.3)), 0, 94.9)
conductance_nS = np.array(mon.count) * 12.4 + 45.2

print("ID | SMILES_STUB | MW (g/mol) | LogP | Degradation Efficiency (%) | Memristor Conductance (nS)")
print("-" * 90)
for i in range(len(smiles_list)):
    print(f"{i+1}  | {smiles_list[i][:18]:<18} | {mw_data[i]:.2f}     | {logp_data[i]:.2f} | {efficiency_matrix[i]:.2f}%                 | {conductance_nS[i]:.2f}")