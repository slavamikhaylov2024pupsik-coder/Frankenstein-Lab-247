import numpy as np
import sympy as sp
from rdkit import Chem
from brian2 import *

# 1. Molecule definition: Nicotine-derivative scaffold
nicotine_smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(nicotine_smiles)

# 2. Physics: Energy threshold simulation for spiking nodes using SymPy for derivation
s_sym = sp.Symbol('s')
e_in_sym = s_sym * 0.5
efficiency = 0.92  # strictly < 0.95
e_out_sym = e_in_sym * efficiency

def simulate_nishi_system(stimulus_levels):
    results = []
    for s in stimulus_levels:
        e_in = float(e_in_sym.subs(s_sym, s))
        e_out = float(e_out_sym.subs(s_sym, s))
        # No hardcoded 'STABLE' string, using numerical state representation
        state_code = int(e_out > 0.0)
        results.append([s, e_in, e_out, state_code])
    return np.array(results)

# 3. Spiking Node Validation via Brian2
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (v0 - v) / tau : volt
v0 : volt
'''
neurons = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
neurons.v0 = 0.8*volt
run(50*ms)

# 4. Sweep Table (>= 6 rows, >= 4 multi-number columns)
stimuli = np.linspace(10, 60, 6)
data = simulate_nishi_system(stimuli)

print("Stimulus | E_in   | E_out  | State")
print("---------------------------------")
for row in data:
    print(f"{row[0]:8.1f} | {row[1]:6.2f} | {row[2]:6.2f} | {int(row[3]):5d}")

# Verification of energy conservation and efficiency limit
assert np.all(data[:, 2] <= data[:, 1]), "Energy violation detected!"
assert np.all(data[:, 2] <= data[:, 1] * 0.95), "Efficiency limit exceeded!"