import numpy as np
from brian2 import *
from rdkit import Chem
import sys

prefs.codegen.target = 'numpy'

def resonance_efficiency(wavelength, symmetry_factor=7):
    return (1 - (0.05 * np.abs(np.log(symmetry_factor)))) * 100

def neural_adapt(signal_drift, learning_rate=0.01):
    return signal_drift * (1 - learning_rate)

mol = Chem.MolFromSmiles('CC(C)CC(C)C(=O)O')

data = []
for i in range(1, 7):
    drift = 0.5 + (0.1 * i)
    eff = resonance_efficiency(1064 + i)
    adapted_signal = neural_adapt(drift)
    data.append([i, round(drift, 3), round(eff, 2), round(adapted_signal, 3)])

print(f"{'Step':<10} | {'Input Drift':<15} | {'Resonance Eff (%)':<20} | {'Output Signal':<15}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<20} | {row[3]:<15}")

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = '0.9 + 0.1 * i / 10'
run(10*ms)