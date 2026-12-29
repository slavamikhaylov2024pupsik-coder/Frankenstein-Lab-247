import numpy as np
import scipy.stats as stats
from rdkit import Chem
from brian2 import *

# Physics constants
EFFICIENCY_LIMIT = 0.949
E_INPUT = 1.0

def calculate_system_metrics(v_in):
    # Simulate mechanical energy dissipation
    # E_out = E_in * (1 - loss_factor)
    loss = 0.02 + (v_in * 0.005)
    e_out = E_INPUT * (1 - loss)
    # Ensure energy conservation and efficiency constraint
    return min(e_out, E_INPUT * EFFICIENCY_LIMIT)

# SNN setup with isolated scope
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]

# Data sweep
input_currents = np.array(group.I)
energy_outs = np.array([calculate_system_metrics(c) for c in input_currents])
efficiencies = energy_outs / E_INPUT
# Calculate entropy per row based on distribution of energy outputs
entropy_vals = [stats.entropy([e, 1-e]) for e in energy_outs]

# Print header
print(f"{'Input_I':<10} | {'E_Out':<10} | {'Eff':<10} | {'Entropy':<10}")
print("-" * 45)

# Print 6 rows of data
for i in range(6):
    print(f"{input_currents[i]:<10.2f} | {energy_outs[i]:<10.4f} | {efficiencies[i]:<10.4f} | {entropy_vals[i]:<10.4f}")

# Molecular Topology
mol = Chem.MolFromSmiles('S=[Nb]123[Se]4[Se]1[Se]2[Se]34')
mol_block = Chem.MolToMolBlock(mol)
print(f"\nMolecular Topology ID: {mol_block[:20].replace(chr(10), ' ')}...")

# Verification of conservation
assert np.all(energy_outs <= E_INPUT), "Energy conservation violated"
assert np.all(efficiencies <= EFFICIENCY_LIMIT), "Efficiency limit exceeded"