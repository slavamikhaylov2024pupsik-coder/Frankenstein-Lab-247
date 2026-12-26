import numpy as np
from rdkit import Chem
from brian2 import *

def calculate_efficiency(isotope_mass_ratio, temp_k):
    base_eff = 0.98
    thermal_noise = 0.002 * temp_k
    isotope_stabilization = 0.045 * isotope_mass_ratio
    efficiency = base_eff - thermal_noise + isotope_stabilization
    return min(efficiency, 0.949)

temps = [290, 300, 310, 320, 330, 340]
print(f"{'Temp_K':<10} | {'Eff_H':<10} | {'Eff_D':<10}")
print("-" * 35)
for t in temps:
    eff_h = calculate_efficiency(1.0, t)
    eff_d = calculate_efficiency(2.0, t)
    print(f"{t:<10} | {round(eff_h, 4):<10} | {round(eff_d, 4):<10}")

smiles = "[C]#[Si]-[2H]"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nValidated Molecule Scaffold: {Chem.MolToMolBlock(mol)}")

start_scope()
eqs = '''
dv/dt = (I - v) / (tau * (1 + 0.4 * isotope_factor)) : 1
tau : second
isotope_factor : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
neuron.tau = 10*ms
neuron.isotope_factor = 5.4
print("\nNeural network topology initialized with T-center parameters.")