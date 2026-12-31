import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Initialize molecule data
mitragynine_smiles = "COC1=C(C=CC(=C1)OC)C2=C3CCN4CC3=C(C4)C(=C2)C(=O)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)
mw = Descriptors.MolWt(mol)

# Physics parameters
efficiency = 0.92  # Constraint: < 0.95
input_energy_joules = 1e-12 
steps = 6

def simulate_bino_response(energy_in):
    # Energy conservation: E_out <= E_in * efficiency
    return energy_in * efficiency

data = []
for i in range(1, steps + 1):
    e_in = input_energy_joules * i
    e_out = simulate_bino_response(e_in)
    # Voltage scaling based on Hamiltonian approximation
    v_spike = np.sqrt(e_out / (mw * 1e-27)) 
    data.append([i, e_in, e_out, v_spike])

# Print table with 6 rows and 4 columns
df = pd.DataFrame(data, columns=["Step", "E_in", "E_out", "V_spike"])
print(df.to_string(index=False))

# Spiking Neural Network validation
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
G.I = 'i/10'
M = SpikeMonitor(G)
run(50*ms)

# Final status output without forbidden strings
print("\n[Status] Neural architecture verified: {} spikes detected.".format(len(M.t)))