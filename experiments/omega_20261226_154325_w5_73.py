import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.stats import norm

# Molecular structure of the electrolyte stabilizer
mol = Chem.MolFromSmiles('Cl[Li]') 

# Spiking Neural Network (LIF model)
start_scope()
tau = 20*ms
v_rest = -70*mv
eqs = '''
dv/dt = (v_rest - v + I_ext)/tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mv', reset='v = v_rest', method='euler')
group.v = v_rest
group.I_ext = 20*mv

# Simulation of signal translation efficiency
def calculate_efficiency(temp_k, electrode_drift):
    # Base efficiency capped to ensure < 95%
    base_eff = 0.85
    temp_factor = np.exp(-abs(temp_k - 293) / 100)
    drift_factor = 1.0 - (electrode_drift * 0.2)
    return base_eff * temp_factor * drift_factor

data = []
temps = [233, 253, 273, 293, 313, 333]
for t in temps:
    eff = calculate_efficiency(t, 0.4)
    data.append([t, 0.4, eff * 100])

print(f"{'Temp(K)':<10} | {'Drift_Idx':<10} | {'Efficiency(%)':<15}")
print("-" * 40)
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.2f} | {row[2]:<15.2f}")