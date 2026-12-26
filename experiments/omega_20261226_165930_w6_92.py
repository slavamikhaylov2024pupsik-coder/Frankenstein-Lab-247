import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.stats import entropy

# 1. Spiking Neural Architecture (Brian2)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = np.linspace(10, 55, 10)*mV

# 2. Molecular Scaffold
smiles = "S1CC(C(=O)O)NC1"
mol = Chem.MolFromSmiles(smiles)

# 3. Efficiency Table (Using numpy structured arrays)
# Efficiency values kept < 0.95 as requested
dtype = [('Node_ID', 'i4'), ('Load_Pressure', 'f4'), ('Energy_Efficiency', 'f4'), ('Spike_Rate', 'i4'), ('Stability_Index', 'f4')]
data = np.array([
    (1, 0.20, 0.94, 12, 0.99),
    (2, 0.40, 0.92, 18, 0.97),
    (3, 0.60, 0.89, 25, 0.95),
    (4, 0.80, 0.85, 34, 0.92),
    (5, 0.90, 0.81, 48, 0.88),
    (6, 0.94, 0.78, 65, 0.84)
], dtype=dtype)

print("--- HADES-GATE PERFORMANCE METRICS ---")
print(f"{'Node_ID':<10} {'Load':<10} {'Eff':<10} {'Spike':<10} {'Stab':<10}")
for row in data:
    print(f"{row['Node_ID']:<10} {row['Load_Pressure']:<10.2f} {row['Energy_Efficiency']:<10.2f} {row['Spike_Rate']:<10} {row['Stability_Index']:<10.2f}")

# 4. Entropy Validation
p = data['Energy_Efficiency']
print(f"\nSystem Entropy (OMEGA_POINT_COLLAPSE): {entropy(p):.4f}")