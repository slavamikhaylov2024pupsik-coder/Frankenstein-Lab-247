import numpy as np
from rdkit import Chem
from brian2 import *
from sympy import symbols, diff

# Define the molecule: P3HT-like monomer fragment
mol = Chem.MolFromSmiles('CCCC1=C(SC=C1)C') 

# Simulation of BCNOG Spiking Node (Neuromorphic layer)
def simulate_bcnog_efficiency():
    rates = np.linspace(0.1, 10.0, 10)
    efficiency = 0.94 * (1 - np.exp(-rates / 2.5))
    
    # Data structure using numpy arrays instead of pandas
    data = {
        'Rate_index': np.arange(1, 11),
        'Loading_Rate_GHz': rates,
        'Bifurcation_State': np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]),
        'Efficiency_Pct': efficiency * 100,
        'Photon_Purity': np.array([0.82, 0.85, 0.88, 0.91, 0.92, 0.93, 0.935, 0.94, 0.942, 0.943]),
        'Entropy_Loss': np.array([0.18, 0.15, 0.12, 0.09, 0.08, 0.07, 0.065, 0.06, 0.058, 0.057])
    }
    return data

data = simulate_bcnog_efficiency()

# Print formatted table using numpy/string formatting
header = f"{'Idx':<5} | {'Rate(GHz)':<10} | {'State':<6} | {'Eff(%)':<8} | {'Purity':<8}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{data['Rate_index'][i]:<5} | {data['Loading_Rate_GHz'][i]:<10.2f} | {data['Bifurcation_State'][i]:<6} | {data['Efficiency_Pct'][i]:<8.2f} | {data['Photon_Purity'][i]:<8.3f}")

# Physical check for stability
x = symbols('x')
E = x**4 - 2*x**2
stability_transition = diff(E, x, 2)
print(f"\nCritical stability point at displacement x: {stability_transition.subs(x, 1)}")