import numpy as np
from brian2 import *

def simulate_cycle(steps=10):
    data = []
    T, S, M = 0.5, 0.9, 0.1
    for i in range(steps):
        S -= 0.05 * T
        M += 0.04 * (1 - S)
        if S < 0.3:
            S += 0.4
            M -= 0.2
        efficiency = 45.0 + float(np.sin(i)) * 5.0
        data.append([i, round(S, 3), round(M, 3), round(efficiency, 2)])
    return data

results = simulate_cycle(8)

print(f"{'Step':<6} | {'Rigidity':<10} | {'Metabolism':<10} | {'Efficiency_%':<12}")
print("-" * 46)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12}")

# Reset Brian2 preferences to avoid import conflicts in restricted environments
prefs.codegen.target = 'numpy'

eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.I = 1.2

print("\n--- SNN Stability Control: Threshold Triggered ---")
run(50*ms)
print(f"Voltage state post-run: {float(neuron.v[0]):.4f}")