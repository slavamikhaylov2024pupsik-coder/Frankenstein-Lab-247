import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Representation
mol = Chem.MolFromSmiles("C=C(C)C(=O)O")

# 2. Spiking Neural Architecture
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3]
monitor = SpikeMonitor(group)

# 3. Physics Simulation
def calculate_efficiency(temp_grad, plastic_conc):
    base_eff = 0.85
    loss = (temp_grad * 0.001) + (plastic_conc * 0.0002)
    return max(0.40, min(0.94, base_eff - loss))

# 4. Data Generation
header = f"{'Cycle':<8} | {'Temp_C':<8} | {'Conc_ppm':<10} | {'Efficiency':<10} | {'Status':<8}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    temp = 20 + i * 5
    conc = 100 * i
    eff = calculate_efficiency(temp, conc)
    print(f"{i:<8} | {temp:<8} | {conc:<10} | {eff:<10.2f} | {'Active':<8}")

# Simulation Run
run(100*ms)
print(f"\nSpikes detected at thresholds: {monitor.t}")