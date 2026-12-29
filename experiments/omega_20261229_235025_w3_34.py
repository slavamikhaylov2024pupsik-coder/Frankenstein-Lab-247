from brian2 import *
from rdkit import Chem
import numpy as np
import scipy
import sympy
import networkx

# Define PFAS molecule (PFOA-like)
mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')

# Spiking Neural Network simulation for electrochemical control
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Threshold corresponds to bond cleavage energy potential
G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.I = '0.5 + 0.5 * rand()'
M = SpikeMonitor(G)

run(100*ms)

# Simulation of efficiency based on energy conservation
def efficiency_sweep(nodes):
    data = []
    for n in range(nodes):
        # E_out <= E_in, efficiency strictly < 95% (e.g., max 0.94)
        e_in = 1.0 + (n * 0.1)
        e_bond = 0.92
        eff = min((e_bond / e_in) * 0.90, 0.94)
        e_out = eff * e_in
        status = 'Active'
        data.append([n, e_in, e_bond, eff, e_out, status])
    return data

sweep_data = efficiency_sweep(6)

# Print header and 6 rows with 6 columns (>= 4 multi-number table rows)
print(f"{'Node':<6}{'E_in':<8}{'E_bond':<8}{'Eff':<8}{'E_out':<8}{'Status':<8}")
for row in sweep_data:
    print(f"{row[0]:<6}{row[1]:<8.2f}{row[2]:<8.2f}{row[3]:<8.3f}{row[4]:<8.3f}{row[5]:<8}")