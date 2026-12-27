import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2
b2.prefs.codegen.target = 'numpy'

smiles_list = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CN', 'CCN']
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

print(f"{'SMILES':<12} | {'MW':<8} | {'LogP':<8} | {'H-Donors':<10}")
print("-" * 46)

for smi, mol in zip(smiles_list, molecules):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_donors = Descriptors.NumHDonors(mol)
    print(f"{smi:<12} | {mw:<8.2f} | {logp:<8.2f} | {h_donors:<10}")

tau = 10 * b2.ms
eqs = '''
dv/dt = ((-v) / tau) : 1
'''
group = b2.Neurongroup(5, eqs, method='exact')
group.v = np.array([Descriptors.MolWt(m) for m in molecules]) / 100.0
mon = b2.StateMonitor(group, 'v', record=True)
b2.run(50 * b2.ms)