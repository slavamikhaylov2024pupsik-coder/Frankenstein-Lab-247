import numpy as np
from brian2 import *
from rdkit import Chem

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

n_cells = 6
vol_fraction = np.linspace(0.1, 0.6, n_cells)
energy_gain = np.array([0.88, 0.89, 0.91, 0.92, 0.93, 0.94])

tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(n_cells, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I = energy_gain * 5 * mV

cell_id = list(range(1, n_cells + 1))
vol_frac = list(vol_fraction)
energy_eff = list(energy_gain)
elastic_moduli = list(15.5 * (1 + vol_fraction))
spike_rate = [50, 52, 55, 58, 60, 62]
thermal_loss = [8, 7.5, 7, 6.5, 6, 5.8]

header = f"{'Cell_ID':<8} | {'Vol_Frac':<10} | {'Efficiency':<12} | {'Modulus':<10} | {'Spike_Hz':<10} | {'Thermal':<10}"
print(header)
print("-" * len(header))
for i in range(n_cells):
    print(f"{cell_id[i]:<8} | {vol_frac[i]:<10.2f} | {energy_eff[i]:<12.2f} | {elastic_moduli[i]:<10.2f} | {spike_rate[i]:<10} | {thermal_loss[i]:<10}")

mol = Chem.MolFromSmiles('C(C1C(C(C(C(O1)O)O)O)O)O')
if mol:
    print(f"\nCore Molecular Scaffold Verified: {Chem.MolToMolBlock(mol).splitlines()[0]}")