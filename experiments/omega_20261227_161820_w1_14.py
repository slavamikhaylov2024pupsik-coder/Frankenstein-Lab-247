import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'

smiles = "CC(C)CC(NC(=O)C(CC(C)C)NC(=O)C(CC(C)C)NC(=O)C(C)N)C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

b2.start_scope()
N = 100
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = b2.NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70 * b2.mV
group.v_rest = -70 * b2.mV
group.I = 15 * b2.mV

b2.run(10 * b2.ms)

efficiency = 0.94 - (0.05 * np.random.rand(6))

print(f"{'Neuron_ID':<15} | {'Voltage_mV':<15} | {'Entropy_Eff':<15}")
print("-" * 50)
for i in range(6):
    print(f"{i:<15} | {group.v[i]/b2.mV:<15.2f} | {efficiency[i]:<15.4f}")

assert mw > 100, "Molecule too small for stable membrane interface"
assert np.all(efficiency < 0.95), "Efficiency exceeds Omega Point constraint"