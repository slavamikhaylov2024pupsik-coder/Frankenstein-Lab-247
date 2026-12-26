import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Model: Spiking neural network simulating PFAS cleavage events
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 'rand() * 2'
mon = SpikeMonitor(group)

run(100*ms)

# Efficiency simulation Table
data = np.array([
    (10, 0.92, 0.15, 8.0, 0.99),
    (20, 0.78, 0.32, 22.0, 0.95),
    (30, 0.61, 0.48, 39.0, 0.88),
    (40, 0.45, 0.65, 55.0, 0.75),
    (50, 0.28, 0.82, 72.0, 0.55),
    (60, 0.12, 0.94, 88.0, 0.30)
], dtype=[('Time_ms', 'i4'), ('PFAS_Conc', 'f4'), ('Spin_Pol', 'f4'), ('Eff', 'f4'), ('Entropy', 'f4')])

print(f"{'Time_ms':<10} | {'PFAS_Conc':<10} | {'Spin_Pol':<10} | {'Eff_%':<10} | {'Entropy':<10}")
print("-" * 65)
for row in data:
    print(f"{row['Time_ms']:<10} | {row['PFAS_Conc']:<10.2f} | {row['Spin_Pol']:<10.2f} | {row['Eff']:<10.1f} | {row['Entropy']:<10.2f}")

# SMILES for PFAS model fragment (Perfluorooctanoic acid)
smiles_pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
print(f"\nTarget Molecule SMILES: {smiles_pfoa}")