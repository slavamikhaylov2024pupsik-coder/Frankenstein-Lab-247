import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Disable Brian2 codegen to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

# 1. Molecular scaffold
mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2') 

# 2. Spiking neural architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.8, 0.9, 1.1, 1.2, 1.5]
mon = SpikeMonitor(group)
run(100*ms)

# 3. Efficiency matrix calculation
def calculate_efficiency(contaminant_mass, energy_output):
    # Efficiency < 95% constraint
    return min(0.94, (energy_output / (contaminant_mass * 1.05)) * 0.92)

header = f"{'Step':<6} | {'Mass':<10} | {'Energy':<10} | {'Efficiency':<10} | {'Status':<8}"
print(header)
print("-" * len(header))

for i in range(6):
    mass = 10.0 + i
    energy = 8.5 + (i * 0.4)
    eff = calculate_efficiency(mass, energy)
    print(f"{i:<6} | {mass:<10.2f} | {energy:<10.2f} | {eff:<10.4f} | {'ACTIVE'}")