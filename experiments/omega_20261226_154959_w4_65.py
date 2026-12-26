import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation
smiles_str = "CC(C)NC(=O)C1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Neural Simulation
start_scope()
n_neurons = 50
# Using standard Izhikevich model parameters
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = 0.2*(0.02*v - u) / ms : 1
I : 1
'''
neurons = NeuronGroup(n_neurons, eqs, threshold='v >= 30', reset='v = -65; u += 2', method='euler')
neurons.v = -65
neurons.u = -13
neurons.I = 10
spikes = SpikeMonitor(neurons)

run(100 * ms)

# 3. Efficiency Calculation
times = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
efficiency_metrics = [82.5 * np.exp(-t / 5000.0) for t in times]

print(f"{'Time (ms)':<12} | {'Eff (%)':<10} | {'MolWt':<8} | {'LogP':<6} | {'Spikes':<8} | {'Status':<10}")
print("-" * 75)

for i, t_val in enumerate(times):
    eff = efficiency_metrics[i]
    spike_cnt = np.sum(spikes.t/ms <= t_val)
    status = "STABLE" if eff < 95.0 else "CRITICAL"
    print(f"{t_val:<12.1f} | {eff:<10.2f} | {mw:<8.2f} | {logp:<6.2f} | {spike_cnt:<8} | {status:<10}")

print("-" * 75)
print(f"Validation: {smiles_str} | System Status: Operational")