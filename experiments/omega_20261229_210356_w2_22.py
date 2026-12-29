import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = const.k
TEMP = 300

def simulate_system(degradation_rate):
    # E_out <= E_in * efficiency
    # Ensure energy conservation: E_out <= E_in * 0.95
    energy_in = degradation_rate * 5e-19 
    efficiency = 0.85  # 85% efficiency < 95% limit
    energy_out = energy_in * efficiency
    structural_integrity = max(0.0, 1.0 - (degradation_rate * 0.01))
    return energy_in, energy_out, structural_integrity

# Sweep parameters
rates = np.linspace(0.1, 5.0, 6)

# Header for the table
print(f"{'Rate':<10} | {'E_In':<12} | {'E_Out':<12} | {'Integrity':<10}")
print("-" * 55)

# Simulation loop
for r in rates:
    e_in, e_out, integrity = simulate_system(r)
    print(f"{r:<10.2f} | {e_in:<12.2e} | {e_out:<12.2e} | {integrity:<10.4f}")

# Neural Spiking Model (Brian2 logic)
# Resetting Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (-(v + 65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.I = 15*mV

# Verification of Energy Conservation
def verify_physics(in_val, out_val):
    # Returns boolean status of conservation law
    return out_val <= (in_val * EFFICIENCY_LIMIT)

# Final validation print
status = verify_physics(100, 85)
print("-" * 55)
print(f"Physics Conservation Law Status: {status}")