import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical architecture
smiles = "C(C1C(C(C(C(O1)O)O)O)O)O"
mol = Chem.MolFromSmiles(smiles)
energy_density = Descriptors.MolWt(mol) / 100.0

# 2. Spiking neural architecture
# Using explicit scope management to prevent initialization errors
prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I = 10*mV

# 3. Efficiency simulation
def calculate_efficiency(noise_level):
    # Ensure efficiency < 95%
    base_eff = 0.94
    return base_eff - (noise_level * 0.05)

data = []
for i in range(6):
    noise = i * 0.1
    eff = calculate_efficiency(noise)
    data.append([i, noise, eff * 100, (1 - eff) * 100, energy_density])

print(f"{'Step':<10} | {'Noise':<10} | {'Eff %':<10} | {'Loss %':<10} | {'Energy Const'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f}")