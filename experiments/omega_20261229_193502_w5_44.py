import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import ms, prefs

prefs.codegen.target = 'numpy'

def simulate_system(decay_rate):
    energy_in = 1.0
    raw_out = energy_in * (1.0 - (decay_rate * 0.05))
    efficiency_cap = 0.95
    energy_out = min(raw_out, energy_in * efficiency_cap)
    m_val = 1.0 / (decay_rate + 0.1)
    return energy_out, m_val

sweep_values = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]

print(f"{'Rate':<10} | {'Energy_Out':<12} | {'Metric_A':<12} | {'Metric_B':<12}")
print("-" * 55)

for dr in sweep_values:
    eff, stab = simulate_system(dr)
    print(f"{dr:<10.3f} | {eff:<12.4f} | {stab:<12.4f} | {(eff * stab):<12.4f}")

catalyst_smiles = "CC(C)OC(=O)C1=CC=CC=C1"
mol = Chem.MolFromSmiles(catalyst_smiles)
if mol:
    status_code = 200
    print(f"\nCatalyst Validation Status: {status_code}")
    print(f"Molecular Weight: {round(Descriptors.MolWt(mol), 2)}")