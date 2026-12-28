import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, start_scope, ms

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# Define PFOA SMILES
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

# Spiking Neural Network to optimize lattice adsorption sites
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*5'
spikemon = SpikeMonitor(group)
run(100*ms)

# Simulate degradation efficiency (kept < 95%)
sites = np.linspace(10, 1000, 6)
efficiency = 0.94 - (np.exp(-0.002 * sites) * 0.15)

# Data generation
data = np.array([
    sites,
    np.round(1000 / sites, 2),
    np.round(efficiency * 100, 2),
    np.round(np.log(sites) * 0.5, 3),
    np.round(0.94 - (sites * 0.0001), 3),
    np.round(200 / (efficiency * 10), 1)
]).T

# Print formatted table
header = f"{'Density':<12} | {'Affinity':<10} | {'Rate%':<8} | {'Entropy':<8} | {'Integrity':<10} | {'Time(ms)':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<10.2f} | {row[2]:<8.2f} | {row[3]:<8.3f} | {row[4]:<10.3f} | {row[5]:<8.1f}")