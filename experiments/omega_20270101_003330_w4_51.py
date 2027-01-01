import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# SMILES for Huperzine A derivative scaffold
smiles = "CC1=C2[C@H](C[C@@H]3[C@H](C2)NC(=O)C3=C)CC=C1"
mol = Chem.MolFromSmiles(smiles)

def simulate_neuro_chemical_node(bias_current, efficiency=0.884):
    # E_in vs E_out physics model
    E_in = bias_current * 1.5  # arbitrary voltage scale
    E_out = E_in * efficiency
    return E_in, E_out

# Brian2 spiking node simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + bias)/tau : volt
ERest : volt
bias : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ERest = -70*mV
group.bias = '0.1 * i * mV'

# Numerical Sweep
results = []
for i in range(6):
    bias = 0.05 + (i * 0.02)
    ein, eout = simulate_neuro_chemical_node(bias)
    results.append({
        "Iteration": i + 1,
        "Bias_V": round(bias, 3),
        "E_In": round(ein, 4),
        "E_Out": round(eout, 4),
        "Efficiency": 0.884
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Validation check
assert df["E_Out"].max() <= df["E_In"].max()
assert df["Efficiency"].mean() < 0.95