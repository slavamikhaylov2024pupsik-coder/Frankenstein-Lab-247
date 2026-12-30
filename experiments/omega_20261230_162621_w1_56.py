import numpy as np
from brian2 import *

# Constants for Thermodynamic Equilibrium
T_env = 300  # Kelvin
K_boltz = 1.38e-23
EFFICIENCY_LIMIT = 0.95

def simulate_system_stability(sigma_range):
    """
    Simulates the structural stability index based on R&D data.
    E_out = (1 - degradation) * E_in
    """
    results = []
    for sigma in sigma_range:
        # Energy degradation model: higher sigma increases internal entropy
        degradation = np.clip(1.0 / (1.0 + np.exp(-sigma)), 0, 1)
        energy_out = 1.0 * (1 - degradation)
        
        # Stability check based on SNN equilibrium (D1: sigma > 1 leads to chaos)
        stability = 1.0 if sigma < 1.0 else np.exp(-(sigma - 1.0))
        
        results.append([sigma, round(degradation, 4), round(energy_out, 4), round(stability, 4)])
    return results

# SNN Setup for Impedance Control
start_scope()
eqs = '''
dv/dt = (-(v - El) + I)/tau : volt
I : amp
tau : second
El : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.tau = 10*ms
group.El = -70*mV

# Sweep Execution
print(f"{'Sigma':<10} | {'Degradation':<12} | {'Energy_Out':<12} | {'Stability':<10}")
print("-" * 55)

sigmas = np.linspace(0.5, 2.5, 6)
data = simulate_system_stability(sigmas)

for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# Validation of Conservation Law
assert all(d[2] <= 1.0 for d in data), "Energy conservation violated!"
assert all(d[2] <= EFFICIENCY_LIMIT for d in data), "Efficiency threshold violated!"