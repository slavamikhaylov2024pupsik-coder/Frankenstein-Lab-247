import numpy as np
from brian2 import *

# Initialize Brian2 scope safely
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 + 0.1*rand()'
run(10*ms)

def efficiency_simulation(n_iterations=6):
    data = []
    for i in range(n_iterations):
        # Simulate stochastic drift
        drift = np.random.normal(0, 0.02)
        # SNN compensation factor based on membrane potential
        compensation = np.mean(group.v) * 0.1
        # Efficiency capped below 95%
        efficiency = 0.94 - abs(drift - compensation)
        data.append([i, round(drift, 4), round(compensation, 4), round(efficiency, 4)])
    return data

results = efficiency_simulation(6)

# Print table
header = f"{'Iter':<6} | {'Entropy_Drift':<15} | {'SNN_Comp':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<15} | {row[2]:<10} | {row[3]:<10}")

# SMILES representation
smiles_core = "CCCC[N+](CCCC)(CCCC)CCCC.[F-]"
print(f"\nCore Mechanism SMILES: {smiles_core}")