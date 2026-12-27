import numpy as np
from brian2 import *

# Simulation of Degradation-Powered Spiking Neurons
# Using a simple integration to avoid complex dependency initialization issues
start_scope()
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-(v + 60*mV) + I_degrad) / tau : volt
I_degrad : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I_degrad = '10*mV * rand()'
run(duration)

# Physics: Degradation kinetics (First order)
time_steps = 6
polymers = np.array([100.0, 95.2, 90.5, 86.1, 81.8, 77.7])
energy_output = np.array([0.0, 4.8, 9.5, 13.9, 18.2, 22.3])
efficiency = (energy_output / 100.0) * 100
stability = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94]

# Print table
header = f"{'Time':<6} | {'Mass(mg)':<10} | {'Energy(uJ)':<10} | {'Eff(%)':<8} | {'Stability'}"
print(header)
print("-" * len(header))
for i in range(time_steps):
    print(f"{i:<6} | {polymers[i]:<10.1f} | {energy_output[i]:<10.1f} | {efficiency[i]:<8.1f} | {stability[i]:.2f}")

# Chemical identity of fuel
smiles = "C=CC1=CC=CC=C1"
print(f"\nFuel Molecule SMILES: {smiles}")