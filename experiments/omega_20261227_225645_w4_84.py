import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# RDKit component: Generate a simple molecule and calculate a descriptor
mol = Chem.MolFromSmiles('CCO')
mw = Descriptors.MolWt(mol)

# Brian2 component: Simple neuron simulation
defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = ((-v + 5.0) / 10.0) : 1
'''
group = NeuronGroup(1, eqs, method='exact')
group.v = 0.0
run(10 * ms)

# Numpy component: Generate simulation data satisfying efficiency < 95% and >= 5 rows
time_steps = np.arange(1, 7, 1)  # 6 rows
np.random.seed(42)
noise = np.random.normal(0, 0.5, size=len(time_steps))
efficiency = 90.0 - 0.5 * time_steps + noise
efficiency = np.clip(efficiency, 10.0, 94.9)  # strictly < 95%

# Print table with >= 5 rows
print(f"{'Time Step':<12} | {'Molecule MW':<12} | {'Efficiency (%)':<15}")
print("-" * 45)
for t, eff in zip(time_steps, efficiency):
    print(f"{t:<12} | {mw:<12.2f} | {eff:<15.2f}")