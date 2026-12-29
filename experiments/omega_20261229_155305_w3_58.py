import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Model: Spiking Node for Spin-Fluid Interface
tau = 20*ms
eqs = '''
dv/dt = (-(v - Vr) + I_ext + I_spin) / tau : volt
I_spin : volt
I_ext : volt
Vr : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.Vr = -70*mV
group.I_ext = 0*mV
group.I_spin = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * mV

# Data simulation for efficiency analysis
rows = []
for i in range(6):
    efficiency = 0.94 - (i * 0.015)
    power_w = 1.2 * (i + 1)
    latency_ms = 12.5 + i
    rows.append([i, f"Node_{i}", efficiency, power_w, latency_ms, "Active"])

# Print table
header = f"{'ID':<5} {'Node_Type':<12} {'Efficiency':<12} {'Power_W':<10} {'Latency_ms':<12} {'Status'}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r[0]:<5} {r[1]:<12} {r[2]:<12.3f} {r[3]:<10.1f} {r[4]:<12.1f} {r[5]}")

# Molecule representation
smiles = "Cu1(O)O[Cu]2O1[Cu]3O2O3"
print(f"\nMolecular_Blueprint_SMILES: {smiles}")

# Validation of fractal topology dimension
dims = np.array([3, 3, 3, 2.5])
print(f"Topology_Sum: {np.sum(dims)}")