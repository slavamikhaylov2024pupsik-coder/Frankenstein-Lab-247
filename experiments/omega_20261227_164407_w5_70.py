import numpy as np
from brian2 import *

def simulate_entropy_pump(cycles=100):
    data = []
    S = 1.0 
    D = 0.05
    for i in range(cycles):
        S_new = S * 0.98 + (np.random.normal(0, 0.01))
        D_new = D * 1.05
        efficiency = (S_new / (S_new + D_new)) * 0.94
        data.append([i, S_new, D_new, efficiency])
        S, D = S_new, D_new
    return data

results = simulate_entropy_pump(6)

print(f"{'Cycle':<8} | {'Rigidity':<10} | {'Defects':<10} | {'Efficiency':<10}")
print("-" * 45)
for row in results:
    print(f"{int(row[0]):<8} | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:.4f}")

start_scope()
# Using a simple model to avoid complex dependency initialization issues
G = NeuronGroup(1, 'dv/dt = (1 - v)/(10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
M = StateMonitor(G, 'v', record=True)
run(50*ms)