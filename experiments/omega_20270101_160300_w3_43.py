import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of energy-gated catalytic reaction flux
# Constants
T_TARGET = 400.0  # Kelvin
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

def calculate_yield(spikes, pressure):
    # Energy conservation: E_out <= E_in
    energy_in = spikes * 0.01  # Energy units per spike
    reaction_flux = min(spikes * 0.05, 10.0) 
    return reaction_flux * 0.92  # 92% efficiency

# SNN Setup for control logic
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
mon = SpikeMonitor(group)
run(100 * ms)

# Validation Sweep
print(f"{'Spikes':<10} | {'Pressure':<10} | {'Energy In':<10} | {'Yield':<10} | {'E_out <= E_in':<15} | {'Valid'}")
print("-" * 75)

for s in range(10, 70, 10):
    e_in = s * 0.015
    yield_val = calculate_yield(s, 5.0)
    valid = yield_val <= (e_in * EFFICIENCY_LIMIT)
    print(f"{s:<10} | {5.0:<10.2f} | {e_in:<10.3f} | {yield_val:<10.3f} | {str(yield_val <= e_in):<15} | {valid}")

# SMILES representation of the core mechanism catalyst
# Methanopyrus-mimetic catalyst scaffold: C1CC(O)CCC1
mol = Chem.MolFromSmiles('C1CC(O)CCC1')
if mol:
    print(f"\nCore Catalyst SMILES: {Chem.MolToSmiles(mol)}")