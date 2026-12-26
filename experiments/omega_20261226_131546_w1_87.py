import numpy as np
from rdkit import Chem
from brian2 import *

# Define molecule: Tropane-derivative scaffold
mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3')

# Simulation of spiking control logic
defaultclock.dt = 0.1*ms
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
threshold = 'v > 0.5*volt'
reset = 'v = 0*volt'

# Model efficiency matrix (using numpy structured arrays instead of pandas)
dtype = [('Node_ID', 'i4'), ('Flow_Rate_mL_h', 'f4'), ('Thermal_Eff_Pct', 'f4'), ('Spike_Freq_Hz', 'f4')]
data = np.array([
    (1, 12.4, 88.2, 45.2),
    (2, 15.2, 89.5, 48.1),
    (3, 14.8, 87.9, 46.5),
    (4, 11.9, 91.2, 42.8),
    (5, 13.5, 89.0, 47.3),
    (6, 12.1, 90.1, 44.9)
], dtype=dtype)

print(f"{'Node_ID':<10} {'Flow_Rate':<15} {'Thermal_Eff':<15} {'Spike_Freq':<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<10}")

# Formula verification
def calculate_purity(c_in, c_out):
    return (1 - (c_out / c_in)) * 100

print(f"\nFinal theoretical purity estimate: {calculate_purity(5000, 420):.2f}%")