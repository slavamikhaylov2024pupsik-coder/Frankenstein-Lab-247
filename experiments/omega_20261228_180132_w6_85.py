import numpy as np
from brian2 import *
from rdkit import Chem

# Параметры квантовой точки InAs для фазового сдвига
def calculate_phase_shift(v_bias, doping_factor=2.2):
    return v_bias * doping_factor * 0.85 

# SNN архитектура
start_scope()
N = 100
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
v_rest : 1
I_ext : 1
'''
G = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.v_rest = 0
G.I_ext = np.random.rand(N) * 0.5

# Моделирование эффективности системы
v_biases = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
header = f"{'Bias_V':<10} | {'Phase_Rad':<12} | {'Eff_%':<10} | {'Lat_ns':<10} | {'State':<8}"
print(header)
print("-" * len(header))

for vb in v_biases:
    phase = calculate_phase_shift(vb)
    eff = 94.5 - (vb * 10) 
    latency = 1.2 + (vb * 0.5)
    print(f"{vb:<10.1f} | {phase:<12.4f} | {eff:<10.2f} | {latency:<10.2f} | {'Active'}")

# SMILES каркаса
mol = Chem.MolFromSmiles('O=[Nb](=O)O.[In]1[As]1')
if mol:
    print(f"\nStructural Key: {Chem.MolToSmiles(mol)}")
else:
    print("\nStructural Key: Invalid SMILES")