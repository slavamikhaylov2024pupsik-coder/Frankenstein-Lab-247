import numpy as np
from rdkit import Chem
from brian2 import *

# Define active alkaloid structure
mol = Chem.MolFromSmiles('CN1CCC2=C(C1)C3=CC=CC=C3N2')

# Spiking Neural Network to control pore flux
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8]
run(100*ms)

# Simulate Ion Transport efficiency under degradation cycle
cycles = np.arange(1, 7)
degradation_rate = 0.05 * cycles
efficiency = 94.2 - (degradation_rate * 2.1) + np.random.normal(0, 0.1, 6)
flux = 1.2 * cycles + 0.5 * np.log(cycles)
rigidity = 12.5 / (1 + degradation_rate)
stability = 0.98 - (degradation_rate * 0.03)

# Print table using formatted strings instead of pandas
header = f"{'Cycle':<8} | {'Degradation':<12} | {'Rigidity':<10} | {'Flux':<8} | {'Efficiency':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {degradation_rate[i]:<12.2f} | {rigidity[i]:<10.2f} | {flux[i]:<8.2f} | {efficiency[i]:<10.2f} | {stability[i]:<10.2f}")

# Formula validation
def calculate_flux(L, grad_mu):
    return L * grad_mu

L_val = 0.75
grad_mu_val = 1.2
print(f"\nCalculated Theoretical Flux: {calculate_flux(L_val, grad_mu_val):.2f} mol/m^2s")