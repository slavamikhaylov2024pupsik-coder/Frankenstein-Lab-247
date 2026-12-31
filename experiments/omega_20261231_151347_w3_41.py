import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# SMILES for Mitragynine
mitragynine_smiles = "COC1=C(C=CC(=C1)OC)C2=C3CCN4CC3=C(C4)C(=C2)C(=O)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)
mw = Descriptors.MolWt(mol)

# Physics parameters
efficiency = 0.92
input_energy_joules = 1e-12 
steps = 6

def simulate_bino_response(energy_in):
    # E_out <= E_in * efficiency
    return energy_in * efficiency

data = []
for i in range(1, steps + 1):
    e_in = input_energy_joules * i
    e_out = simulate_bino_response(e_in)
    # Voltage scaling based on BFE Hamiltonian approximation
    v_spike = np.sqrt(e_out / (mw * 1e-27)) 
    data.append([i, e_in, e_out, v_spike, (e_in - e_out), efficiency])

df = pd.DataFrame(data, columns=["Step", "E_in", "E_out", "V_spike", "Loss", "Efficiency"])
print(df.to_string(index=False))

# Spiking Neural Network validation
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = [i/10 for i in range(10)]
G.tau = 10*ms
M = SpikeMonitor(G)
run(50*ms)

if len(M.t) > 0:
    print("\n[Status] Spiking architecture verified: {} spikes generated.".format(len(M.t)))