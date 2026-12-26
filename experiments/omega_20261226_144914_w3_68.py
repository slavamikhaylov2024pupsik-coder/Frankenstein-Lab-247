from brian2 import *
from rdkit import Chem
import numpy as np

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I_ext)/tau : volt
I_ext : volt
'''
group = NeuronGroup(5, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I_ext = '12*mV * rand()'
run(10*ms)

mol = Chem.MolFromSmiles('c1ccccc1-c2ccccc2-n3cccc3')
smiles_out = Chem.MolToSmiles(mol)

print(f"{'Iter':<6}{'Load':<8}{'Efficiency':<12}{'Status':<10}")
print("-" * 36)

for i in range(6):
    load_factor = 0.85 + (i * 0.02)
    efficiency = (0.94 - (i * 0.02)) * 100
    status = "STABLE" if efficiency > 80 else "CRITICAL"
    print(f"{i:<6}{load_factor:<8.2f}{efficiency:<12.2f}{status:<10}")

print(f"\nCore Molecule: {smiles_out}")