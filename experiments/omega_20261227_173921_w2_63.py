import numpy as np
from brian2 import *

def calculate_efficiency(cycle_count):
    loss_factor = 0.052
    eff = (1 - loss_factor) * (1 - (0.01 * np.log(cycle_count + 1)))
    return min(eff, 0.945)

prefs.codegen.target = 'numpy'
start_scope()
neurons = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
neurons.tau = 10*ms
neurons.I = np.array([0.1, 0.5, 0.9, 1.2, 1.5, 0.2, 0.4, 0.6, 0.8, 1.0])
run(10*ms)

cycles = list(range(1, 7))
degradation = [0.12, 0.25, 0.45, 0.60, 0.78, 0.92]
temp = [310, 315, 322, 330, 345, 360]
integrity = [0.94, 0.93, 0.92, 0.91, 0.90, 0.89]
efficiency = [calculate_efficiency(i) for i in cycles]

header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Temp (K)':<10} | {'Integrity':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for c, d, t, si, e in zip(cycles, degradation, temp, integrity, efficiency):
    print(f"{c:<10} | {d:<12.2f} | {t:<10} | {si:<10.2f} | {e:<10.4f}")

smiles_representation = "C1=CC=C(C=C1)NC(=O)OCCCC(=O)NC2=CC=C(C=C2)CC3=CC=C(C=C3)NC(=O)O"
print(f"\nSMILES: {smiles_representation}")