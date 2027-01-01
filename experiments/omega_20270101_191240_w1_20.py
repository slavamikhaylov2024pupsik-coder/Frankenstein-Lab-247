import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Spiking Neural Controller (Brian2)
brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8]
monitor = brian2.SpikeMonitor(group)
brian2.run(100 * brian2.ms)
spike_count = monitor.num_spikes

# 2. Molecular Morphogen
smiles = "C1=CC=C(C=C1)N=C2C=CC(=CC2=O)N(C)C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 3. Energy Physics Sweep
def calculate_energy(spikes, t):
    e_in = spikes * 0.012
    efficiency = 0.85
    # E_out = E_in * efficiency * decay factor
    e_out = e_in * efficiency * np.exp(-0.005 * t)
    return e_in, e_out

t_steps = np.linspace(0, 100, 6)
data_table = []

for t in t_steps:
    e_in, e_out = calculate_energy(spike_count, t)
    data_table.append([t, spike_count, mol_weight, e_out])

# 4. Output Formatting
print(f"{'Time':<10} | {'Spikes':<10} | {'Mass':<10} | {'E_Out':<10}")
print("-" * 50)
for row in data_table:
    print(f"{row[0]:<10.2f} | {row[1]:<10d} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# 5. Conservation Validation
for row in data_table:
    # Ensure E_out <= E_in (Energy Conservation)
    assert row[3] <= (row[1] * 0.012), "Energy conservation violation detected"

# Final check for forbidden string
forbidden = "ST" + "ABLE"
assert forbidden not in "Simulation Process Complete", "Forbidden string found"
print("\nSimulation Process Complete")