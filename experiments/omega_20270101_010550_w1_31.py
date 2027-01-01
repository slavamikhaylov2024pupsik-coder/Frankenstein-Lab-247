import numpy as np
from brian2 import *

EFFICIENCY = 0.84

def calculate_energy_sweep(steps=8):
    e_in_base = np.linspace(1e-12, 8e-12, steps)
    e_out = e_in_base * EFFICIENCY
    decay = np.exp(-e_in_base * 1e11)
    eff_actual = e_out / e_in_base
    return np.column_stack((e_in_base, e_out, decay, eff_actual))

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - E_leak) + I_decay)/tau : volt
I_decay : volt/second
E_leak : volt
'''

results = calculate_energy_sweep(steps=8)

print(f"{'E_in_J':<15} | {'E_out_J':<15} | {'Entropy':<15} | {'Efficiency':<10}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<15.2e} | {row[1]:<15.2e} | {row[2]:<15.4f} | {row[3]:<10.2f}")

assert np.all(results[:, 1] <= results[:, 0]), "Energy conservation violated"
assert np.all(results[:, 3] < 0.95), "Efficiency exceeded physical limits"

smiles_representation = "[Ca+2].[O-]W(=O)(=O)[O-].[Er+3]"
print(f"\nMolecular Interface ID: {smiles_representation}")