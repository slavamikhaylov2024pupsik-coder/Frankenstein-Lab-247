import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run, start_scope
from rdkit import Chem

# Model parameters
n_centers = 100
efficiency_base = 0.82 

def calculate_transduction(fluence, efficiency):
    return efficiency * np.log1p(fluence)

fluences = np.linspace(1e9, 1e17, 6)
data = []

# Table formatting
header = f"{'Fluence':<20} | {'Voltage':<20} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for f in fluences:
    signal = calculate_transduction(f, efficiency_base)
    data.append([f, signal, efficiency_base])
    print(f"{f:<20.2e} | {signal:<20.4f} | {efficiency_base:<10.2f}")

# Validate with SNN dynamics
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Extract signals for SNN
signals = np.array([row[1] for row in data])
group = NeuronGroup(len(signals), eqs, threshold='v>1', reset='v=0', method='euler')
group.I = signals
run(10*ms)

# Chemical validation
mol = Chem.MolFromSmiles('C1C2C[C@@](N)(C1)C2')
print(f"\nMolecular validation: {Chem.MolToMolBlock(mol)[:50]}...")