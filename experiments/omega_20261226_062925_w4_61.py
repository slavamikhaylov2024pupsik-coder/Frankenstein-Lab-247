import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope, run

# Parameters
stress_levels = np.linspace(100, 800, 6)
efficiency = 0.94 - (stress_levels / 10000)

# Brian2 simulation scope
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v - ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ER = -70 * mV
group.I = 20 * mV
run(10 * ms)

# Data
austenite_vol = [30, 28, 25, 20, 15, 10]
energy_harvested = [5.2, 8.4, 12.1, 16.5, 21.0, 25.8]

# Table output
header = f"{'Stress_MPa':<12} | {'Aust_Vol_%':<12} | {'Energy_mJ':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(stress_levels)):
    print(f"{stress_levels[i]:<12.1f} | {austenite_vol[i]:<12} | {energy_harvested[i]:<12.1f} | {efficiency[i]:.4f}")

# Molecular representation
smiles_code = "O=C(O)C1=CC=CC=C1[N+](=O)[O-].C1=CC=CC=C1"
print(f"\nSurface Stabilizer SMILES: {smiles_code}")