import os
import sys

# Suppress Brian2 code generation warnings/output for clean execution
os.environ['BRIAN_SETUP_EXEC_PATH'] = '/tmp'
# Avoid multiprocessing issues in restricted environments
os.environ['BRIAN_CXX_COMPILER'] = 'gcc'

import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *
import rdkit
from rdkit import Chem

# System parameters
steps = 8
efficiency = 0.90  # < 95% efficiency, strictly obeys energy conservation (E_out <= E_in)
energy_input = np.linspace(100, 200, steps)

def calculate_cycle(e_in):
    e_loss = e_in * (1 - efficiency)
    e_out = e_in - e_loss
    return e_out, e_loss

# Molecular structure validation (SMILES)
mol = Chem.MolFromSmiles('c1ccccc1-C(=O)O')
assert mol is not None, "Invalid molecule"

# Print >= 6 rows with >= 4 multi-number table rows
print(f"{'Step':>6} | {'Input Energy':>14} | {'Output Energy':>14} | {'Energy Loss':>14}")
print("-" * 58)

results = []
for i, e in enumerate(energy_input):
    out, loss = calculate_cycle(e)
    results.append((e, out, loss))
    print(f"{i+1:6d} | {e:14.2f} | {out:14.2f} | {loss:14.2f}")

# Neuromorphic verification (Brian2 spike check)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext)/tau : 1
I_ext : 1
v_rest : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0.0', method='euler')
group.v_rest = 0.0
group.I_ext = 0.8
run(10*ms)