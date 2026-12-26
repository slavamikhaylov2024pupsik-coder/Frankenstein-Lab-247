import numpy as np
from brian2 import *

def calculate_viscosity(stress, temp=300):
    k_b = 1.38e-23
    v_flow = 1.0e-27
    delta_g = 5.0e-20
    return (k_b * temp / v_flow) * np.exp(delta_g / (k_b * temp)) * np.exp(-stress / 1e9)

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3]

stress_levels = np.linspace(0, 0.5e9, 6)
print(f"{'Stress (Pa)':<15} | {'Viscosity (Pa·s)':<20} | {'Efficiency':<10}")
print("-" * 55)

for s in stress_levels:
    eta = calculate_viscosity(s)
    efficiency = 0.94 - (s / 1e10)
    print(f"{s:<15.2e} | {eta:<20.2e} | {efficiency:<10.4f}")

from rdkit import Chem
mol = Chem.MolFromSmiles('O=[Ti]=O')
print(f"\nActive catalyst SMILES: {Chem.MolToSmiles(mol)}")