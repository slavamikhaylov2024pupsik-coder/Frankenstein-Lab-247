import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

n_neurons = 10
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 + 0.1 * i' 

def calculate_de(toxicity, adaptation_factor):
    base_de = 0.98
    loss = (toxicity * 0.05)
    recovery = adaptation_factor * 0.02
    return max(0, min(0.94, base_de - loss + recovery))

header = f"{'Toxicity_uM':<15} | {'Adaptation':<15} | {'Efficiency':<15}"
print(header)
print("-" * len(header))

# Run simulation loop
for t in range(6):
    toxicity_level = t * 0.2
    run(10*ms)
    # Calculate state based on membrane potential distribution
    adaptation = np.mean(group.v[:])
    de = calculate_de(toxicity_level, adaptation)
    print(f"{toxicity_level:<15.2f} | {adaptation:<15.4f} | {de:<15.4f}")

smiles_core = "OC[C@@H](O1)[C@@H](O)[C@H](O)[C@@H](C(=O)O)[C@H]1OC(C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)=O"
print(f"\nCore Molecular Mechanism (SMILES): {smiles_core}")