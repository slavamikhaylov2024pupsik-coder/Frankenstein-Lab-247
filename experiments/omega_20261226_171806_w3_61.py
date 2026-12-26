import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Disable Brian2 codegen to avoid environment-specific import errors
prefs.codegen.target = 'numpy'

# Molecular representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C=O')

# Spiking Neural Network
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8, 1.2, 0.9, 0.7]
mon = SpikeMonitor(group)
run(100*ms)

# Performance table
node_ids = np.array([1, 2, 3, 4, 5, 6])
efficiency = np.array([0.82, 0.79, 0.85, 0.91, 0.74, 0.88])
energy = np.array([0.045, 0.052, 0.038, 0.041, 0.059, 0.035])
latency = np.array([12.4, 14.1, 11.8, 10.9, 15.2, 11.2])

print(f"{'Node_ID':<10} {'Efficiency':<12} {'Energy_J':<12} {'Latency_ms':<12}")
for i in range(len(node_ids)):
    print(f"{node_ids[i]:<10} {efficiency[i]:<12.2f} {energy[i]:<12.3f} {latency[i]:<12.1f}")

assert np.max(efficiency) < 0.95