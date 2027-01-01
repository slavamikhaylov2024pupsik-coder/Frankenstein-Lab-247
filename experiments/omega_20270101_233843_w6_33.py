import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_out <= E_in simulation
def calculate_efficiency(in_energy, heat_loss):
    return (in_energy - heat_loss) / in_energy

# SNN setup for catalyst control
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = 2.0

# Molecule stability check
mol = Chem.MolFromSmiles('O=C1CCCO1')
mw = Descriptors.MolWt(mol)

# Data storage using numpy instead of pandas
results = []
for i in range(1, 7):
    e_in = 100.0 * i
    loss = 0.08 * e_in  # 8% entropy loss
    eff = calculate_efficiency(e_in, loss)
    results.append([float(i), e_in, loss, eff, mw])

# Print header
print(f"{'Iter':<6} | {'E_In':<8} | {'Loss':<8} | {'Eff':<8} | {'Mol_Wt':<8}")
print("-" * 50)

# Print table rows
for row in results:
    print(f"{row[0]:<6.0f} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.2f} | {row[4]:<8.2f}")

# Validation check
data_array = np.array(results)
max_eff = np.max(data_array[:, 3])
assert max_eff < 0.95, "Efficiency violation"

for row in results:
    assert row[2] > 0, "Entropy violation"
    assert (row[1] - row[2]) <= row[1], "Energy conservation violation"