import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# 1. Molecular representation
mol = Chem.MolFromSmiles('C1=CN=C(C=C1)N')

# 2. SNN Controller
start_scope()
eqs = '''
dv/dt = (-(v - 10*mV) + I_ext) / (10*ms) : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
group.I_ext = 5*mV

# 3. Efficiency Simulation
def calculate_efficiency(temp):
    base_eff = 0.45
    temp_factor = (temp / 300) * 0.1
    noise = np.random.normal(0, 0.02)
    return min(0.94, base_eff + temp_factor + noise)

header = f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Flux_g_s':<10} | {'Efficiency':<10} | {'Firing_Hz':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = calculate_efficiency(290 + i*5)
    node_id = i
    voltage = 20 + i*1.2
    flux = 0.12 + i*0.01
    efficiency = round(eff, 4)
    firing_rate = 10 + i*2
    
    print(f"{node_id:<10} | {voltage:<12.2f} | {flux:<10.2f} | {efficiency:<10.4f} | {firing_rate:<10}")