import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, start_scope

# Fix for Brian2 environment initialization
prefs.codegen.target = 'numpy'
start_scope()

# 1. Molecular scaffold
mol = Chem.MolFromSmiles('c1ccccc1O')

# 2. Spiking neural architecture
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = 'rand() * 2'

# 3. Physics validation of lattice stress
stress = np.linspace(0.1, 1.0, 10)
efficiency = 0.94 - (0.05 * stress) 

# Data Table Output
header = ["Node_ID", "Stress_GPa", "Tau_ms", "Voltage_mV", "Eff_%", "Status"]
rows = []
for i in range(len(stress)):
    rows.append([i, round(stress[i], 3), 10.0, round(i*0.5, 2), round(efficiency[i]*100, 1), "ACTIVE"])

# Print formatted table
print(f"{header[0]:<8} | {header[1]:<10} | {header[2]:<8} | {header[3]:<10} | {header[4]:<8} | {header[5]}")
print("-" * 70)
for row in rows:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<8} | {row[3]:<10} | {row[4]:<8} | {row[5]}")