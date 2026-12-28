import numpy as np
from brian2 import *
from rdkit import Chem

# Initialize simulation environment
start_scope()

# SMILES representation
smiles = "C(C(C(=O)N)C(C(=O)N)C)N" 
mol = Chem.MolFromSmiles(smiles)

# Neuron model with leaky integration
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
mon = SpikeMonitor(group)

def simulate_cycle():
    data = []
    # 6 states of degradation
    degradation_levels = np.linspace(0.1, 0.9, 6)
    for d in degradation_levels:
        # Efficiency capped below 95%
        efficiency = (1.0 - d) * 0.94 
        group.I = d * 5 
        run(50*ms)
        spike_count = len(mon.t)
        data.append([d, spike_count, efficiency])
        # Reset monitor for next iteration
        mon.reinit()
        group.v = 0
    return data

results = simulate_cycle()

print(f"{'Degradation':<12} | {'Spike_Count':<12} | {'Efficiency':<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12} | {row[2]:<10.3f}")