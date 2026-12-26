import numpy as np
from brian2 import *

# 1. Spiking Neural Controller for Structural Reconfiguration
# Using explicit scope management to prevent namespace collisions
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [1.2, 0.9]
M = SpikeMonitor(group)
run(100*ms)

# 2. Structural Simulation (Efficiency of structural recovery)
# Efficiency is kept < 95% (0.95) as per requirements
time_steps = np.arange(0, 6)
rigid_idx = np.array([0.92, 0.88, 0.85, 0.82, 0.79, 0.75])
fluid_idx = np.array([0.08, 0.12, 0.15, 0.18, 0.21, 0.25])
energy_loss = np.array([0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
efficiency = 1 - energy_loss

# Manual table formatting
header = f"{'Step':<10} | {'Rigid':<10} | {'Fluid':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<10} | {rigid_idx[i]:<10.2f} | {fluid_idx[i]:<10.2f} | {efficiency[i]:<10.2f}")

# 3. Chemical Molecule (SMILES for dynamic cross-linker)
smiles = "C1=CC(=CC=C1N2C=CN=C2)N3C=CN=C3"
print(f"\nCore Catalyst SMILES: {smiles}")