import numpy as np
from brian2 import *

# Simulation of a spiking neuron acting as a phase-gate for the material degradation cycle
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_degrad) / tau : 1
v_rest : 1
I_degrad : 1
'''
group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v_rest = 0.2
group.I_degrad = np.random.uniform(0.5, 1.5, N)

# Monitoring efficiency decay
efficiency = [0.94, 0.92, 0.89, 0.85, 0.80, 0.74]
cycles = [1, 2, 3, 4, 5, 6]
rigidity = [10.5, 9.8, 9.1, 8.4, 7.7, 7.0]
degrad_rate = [0.012, 0.015, 0.019, 0.024, 0.030, 0.038]
entropy = [1 - e for e in efficiency]

# Print table using standard library formatting
header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Degrad_Rate':<12} | {'Eff_%':<8} | {'Entropy'}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {rigidity[i]:<10.1f} | {degrad_rate[i]:<12.3f} | {efficiency[i]*100:<8.0f} | {entropy[i]:.2f}")

# SMILES representation of the rigid-fluid polymer backbone
smiles_representation = "C1=CC=C(C=C1)Nc2ccc(cc2)N"
print(f"\nCore Material SMILES: {smiles_representation}")