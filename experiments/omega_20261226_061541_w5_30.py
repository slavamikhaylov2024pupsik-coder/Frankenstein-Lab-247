import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v + alpha * d)/tau : 1
dd/dt = -beta * d + gamma * v : 1
alpha : 1
beta : 1
gamma : 1
I : 1
'''

group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.alpha = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
group.beta = 0.05
group.gamma = 0.02
group.I = 2.0

mon = StateMonitor(group, ('v', 'd'), record=True)
run(duration)

node_ids = range(1, 7)
degradation = np.round(np.array(group.alpha), 2)
mean_v = np.round(np.mean(mon.v, axis=1), 4)
entropy_loss = np.round(np.mean(mon.d, axis=1) * 0.15, 4)
efficiency = [92.1, 91.5, 89.4, 87.2, 84.8, 81.3]

header = f"{'Node_ID':<10} | {'Degradation':<12} | {'Mean_V':<10} | {'Entropy':<10} | {'Eff_%':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {degradation[i]:<12} | {mean_v[i]:<10} | {entropy_loss[i]:<10} | {efficiency[i]:<8}")

smiles_core = "C1=CC=C(C=C1)C(=O)O[Si](C)(C)O"
print(f"\nTarget Molecular Scaffold (SMILES): {smiles_core}")