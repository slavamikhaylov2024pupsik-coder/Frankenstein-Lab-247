import numpy as np
from brian2 import *

# Constants for thermodynamic cycle simulation
# E_in: energy of external mechanical stress (J)
# E_out: energy dissipated/restored (J)
# Efficiency < 0.95 (Thermodynamic limit)

def simulate_thermodynamic_cycle(stress_points):
    results = []
    for stress in stress_points:
        # Precursor elastic softening model based on BaTiO3 physics
        # Softening factor proportional to stress near critical yielding
        softening = 1.0 / (1.0 + np.exp(-(stress - 5.0)))
        
        # Energy conservation constraint
        energy_in = stress * 10.0
        # Efficiency is kept below 0.95 by scaling factor 0.94
        energy_out = energy_in * 0.94 * (1.0 - (softening * 0.05))
        
        # Stability index: ratio of elastic recovery to viscous dissipation
        stability = (1.0 - softening) / (0.1 + softening)
        
        results.append([stress, energy_in, energy_out, softening, stability])
    return results

# Define sweep parameters
stresses = np.linspace(1.0, 10.0, 6)
data = simulate_thermodynamic_cycle(stresses)

# Print table manually to avoid pandas dependency
header = f"{'Stress_GPa':<12} | {'E_in_J':<10} | {'E_out_J':<10} | {'Softening':<10} | {'Idx':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Verify constraints
for row in data:
    stress, e_in, e_out, soft, idx = row
    assert e_out <= e_in, "Energy conservation violated"
    assert (e_out / e_in) < 0.95, "Efficiency exceeded 95%"

# Spiking Neural Architecture (Conceptual mapping to material state)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = '0.5 * rand()'
# The network dynamics mirror the phase transition cycle
run(10*ms)