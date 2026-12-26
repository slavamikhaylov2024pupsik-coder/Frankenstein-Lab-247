import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run, start_scope

# Parameters: degradation (x) -> flexibility (k) -> efficiency (eff)
x = np.linspace(0.1, 0.9, 6) 
k = 1.0 / (x + 0.1)          
eff = 94.5 * (1 - x**2)      

# Data generation
headers = ["Degradation", "Flexibility", "THz_Shift", "Energy_uW", "Efficiency"]
data = np.column_stack((x, k, np.sqrt(x) * 10, x * 50, eff))

# Print table
print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<12} | {headers[4]:<12}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<12.2f} | {row[4]:<12.2f}")

# SNN model for contact control
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.9, 0.6]
run(100 * ms)

# SMILES representation
smiles = "C1=CC=C(C(=C1)C(=O)O)OC(=O)C" 
print(f"\nActive Molecule SMILES: {smiles}")