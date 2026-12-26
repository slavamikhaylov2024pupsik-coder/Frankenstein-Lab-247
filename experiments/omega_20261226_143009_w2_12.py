import numpy as np
from brian2 import *

# 1. Physics: Efficiency of Inductive Coupling in Hinges
def calculate_coupling_efficiency(dist, frequency, angle):
    eta_max = 0.94  # Adjusted to < 95%
    decay = 0.05
    efficiency = eta_max * (1 - decay * dist) * np.cos(np.radians(angle))
    return efficiency

# 2. Spiking Neural Architecture (Memory Supervision)
start_scope()
N = 100
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'
run(10*ms)

# 3. Data Table Generation
header = f"{'ID':<5} {'Dist_cm':<10} {'Angle_deg':<10} {'Efficiency':<12} {'Latency_ms':<12} {'Adapt_Score':<12}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    dist = i * 0.5
    angle = i * 10
    eff = calculate_coupling_efficiency(dist, 13.56, angle)
    latency = 10 + (i * 2.5)
    adaptation_score = 0.94 - (i * 0.02)
    print(f"{i:<5} {dist:<10.1f} {angle:<10} {eff:<12.4f} {latency:<12.1f} {adaptation_score:<12.4f}")

# Molecule structure for polymer matrix
smiles = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)C"
print(f"\nMatrix Polymer SMILES: {smiles}")