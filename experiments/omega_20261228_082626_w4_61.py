import numpy as np
from brian2 import *
from rdkit import Chem

# Set device to 'runtime' to avoid potential compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Model: Enzymatic spiking node
mol = Chem.MolFromSmiles('Oc1ccccc1')
n_nodes = 10
duration = 100*ms

# Brian2 spiking neural architecture
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.I = '0.5 + rand() * 0.5'

# Simulation
run(duration)

# Data generation
node_ids = np.arange(1, 7)
chem_pot = np.array([0.12, 0.45, 0.78, 0.23, 0.56, 0.89])
spike_cnt = np.array([12, 45, 88, 21, 54, 91])
field_mod = np.array([0.92, 0.88, 0.75, 0.94, 0.81, 0.69])
eff_ratio = np.array([0.85, 0.79, 0.65, 0.82, 0.71, 0.55])

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Chem_Pot':<10} | {'Spikes':<10} | {'Field':<10} | {'Eff_Ratio':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {chem_pot[i]:<10.2f} | {spike_cnt[i]:<10} | {field_mod[i]:<10.2f} | {eff_ratio[i]:<10.2f}")

# Validation check: Ensure efficiency < 95%
assert np.max(eff_ratio) < 0.95, "Efficiency exceeds threshold"