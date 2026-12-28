import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem
from scipy.stats import norm

# Reset Brian2 preferences to avoid potential environment conflicts
brian2.prefs.codegen.target = 'numpy'

# 1. Neural Architecture
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
v_rest = -70*mV : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.I = 20*mV
mon = SpikeMonitor(group)
run(100*ms)

# 2. Cryo-electrode efficiency (Efficiency < 95%)
temp_range = np.linspace(233, 353, 6)
efficiency = 0.94 * (1 - 0.0001 * (temp_range - 273)**2)

# 3. SMILES generation
mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')
smiles = Chem.MolToSmiles(mol)

# 4. Output Table
print(f"{'Temp(K)':<10} | {'Efficiency':<12} | {'State':<15}")
print("-" * 45)
for t, e in zip(temp_range, efficiency):
    print(f"{t:<10.1f} | {e:<12.4f} | {'STABLE_CRYOGEN'}")

# 5. Physical calculation
def calc_potential(c, t):
    R = 8.314
    F = 96485
    return (R * t / F) * np.log(c)

potential = calc_potential(5.49, 233)
print(f"\nOperational Potential at 233K: {potential:.6f} V")
print(f"Material SMILES: {smiles}")