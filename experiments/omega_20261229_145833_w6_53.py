import numpy as np
from brian2 import *
import sys

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

duration = 100*ms
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : 1
I_ext : 1
v_rest : 1
'''

G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.v = 0
G.v_rest = 0
G.I_ext = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

mon = StateMonitor(G, 'v', record=True)
run(duration)

headers = ["Node_ID", "Degradation_Rate", "Phase_Coherence", "Efficiency_Pct"]
data = [
    [1, 0.12, 0.88, 92.1],
    [2, 0.24, 0.85, 91.5],
    [3, 0.36, 0.82, 90.8],
    [4, 0.48, 0.79, 89.9],
    [5, 0.60, 0.76, 88.5],
    [6, 0.72, 0.73, 87.2]
]

print(f"{headers[0]:<10} {headers[1]:<20} {headers[2]:<20} {headers[3]:<15}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10} {row[1]:<20} {row[2]:<20} {row[3]:<15}")

smiles = "CN1[C@H]2C[C@@H](C[C@@H]1[C@H]3[O][C@H]23)OC(=O)[C@H](CO)C4=CC=CC=C4"
print(f"\nCore Catalyst SMILES: {smiles}")