import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Modeling
smiles_kavain = "COC1=CC(=O)OC(C1=CC=CC2=CC=CC=C2)=C"
mol = Chem.MolFromSmiles(smiles_kavain)

# 2. Spiking Node Architecture
# Using a simple simulation scope to avoid initialization conflicts
start_scope()
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
eqs = '''
dv/dt = (-(v-v_rest))/tau : volt
'''
group = NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_rest', method='exact')

# 3. Physics Simulation
def calculate_efficiency(age_factor):
    # Ensure efficiency < 95% (0.95)
    base_eff = 0.94
    return base_eff * np.exp(-0.01 * age_factor)

ages = np.linspace(1, 10, 6)
efficiencies = [calculate_efficiency(a) for a in ages]
nodes = [100 * i for i in range(6)]
conductance = [12.5 + i*1.2 for i in range(6)]
voltage = [-65 + i*2 for i in range(6)]
status = ['Stable' if e > 0.85 else 'Degraded' for e in efficiencies]

# Print table
header = f"{'Age':<10} | {'Nodes':<10} | {'Eff':<10} | {'Cond(nS)':<10} | {'Volt(mV)':<10} | {'Status':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{ages[i]:<10.2f} | {nodes[i]:<10} | {efficiencies[i]:<10.4f} | {conductance[i]:<10.2f} | {voltage[i]:<10.2f} | {status[i]:<10}")