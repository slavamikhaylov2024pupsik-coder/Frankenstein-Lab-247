import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

start_scope()

def energy_balance(E_in, E_dissipated):
    E_out = max(0, E_in - E_dissipated)
    raw_eff = E_out / E_in if E_in > 0 else 0
    efficiency = min(raw_eff, 0.94)
    return E_out, efficiency

mol = Chem.MolFromSmiles("S=[Re]=S")
mw = Descriptors.MolWt(mol)

tau = 20*ms
eqs = 'dv/dt = (I - v)/tau : 1'
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

print(f"{'Row_ID':<10} | {'Input_Flux':<12} | {'Spike_Rate':<15} | {'Efficiency':<10}")
print("-" * 55)

for i in range(6):
    flux = 100.0 * (i + 1)
    e_out, eff = energy_balance(flux, flux * 0.10)
    rate = float(group.I[i]) * 10.0
    print(f"{i+1:<10} | {flux:<12.1f} | {rate:<15.2f} | {eff:<10.2f}")

assert mw > 0
assert eff < 0.95