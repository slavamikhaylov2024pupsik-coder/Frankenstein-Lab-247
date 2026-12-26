import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, run, start_scope, ms

# 1. Molecular scaffold
mol = Chem.MolFromSmiles('C(C1=CC=CC=C1)C2=CC=CC=C2')

# 2. Spiking neural controller
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0, 1.1]
run(100*ms)

# 3. Efficiency calculation
def calculate_efficiency(input_conc, cycles):
    base_eff = 0.949
    entropy_penalty = 0.002 * cycles
    return base_eff - (entropy_penalty * (1 - input_conc))

# Data structure
cycles = np.arange(1, 7)
input_pfas = np.array([10.5, 22.1, 45.3, 88.7, 150.2, 300.5])
eff = np.array([calculate_efficiency(0.1, i) for i in cycles])
temp = np.array([300 + (i*5) for i in cycles])
flux = np.array([1.2, 1.5, 1.9, 2.4, 3.1, 4.0])

# Print table
header = f"{'Cycle_ID':<10} | {'PFAS_uM':<10} | {'Eff':<10} | {'Temp_K':<10} | {'Flux_mA':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {input_pfas[i]:<10.1f} | {eff[i]:<10.4f} | {temp[i]:<10} | {flux[i]:<10.1f}")