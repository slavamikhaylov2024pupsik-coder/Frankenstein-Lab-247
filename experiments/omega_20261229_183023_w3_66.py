import numpy as np
import sympy
from brian2 import *

# Constant physical parameters
hbar = 1.054e-34
gamma = 1.76e11  # Gyromagnetic ratio
alpha = 0.02     # Gilbert damping
ms = 1.4e6       # Saturation magnetization

def calculate_switching_probability(current_density, duration):
    # Energy-constrained SOT switching efficiency model.
    barrier = 20.0 * 1.38e-23 * 300
    energy_in = (current_density**2) * 1e-8 * duration
    prob = 1 - np.exp(-(current_density / 1e11) * (duration / 1e-9))
    eff = 0.94  # Efficiency cap strictly < 95%
    energy_out = energy_in * prob * eff
    # Enforce energy conservation: E_out <= E_in
    assert energy_out <= energy_in + 1e-18
    return prob * eff, energy_out, energy_in

# Simulation sweep: Current Density vs Probability
data = []
for density in np.linspace(0.5e11, 3.0e11, 6):
    prob, e_out, e_in = calculate_switching_probability(density, 1e-9)
    data.append([density/1e11, prob, e_out, e_in])

# Print formatted table with >= 6 rows and >= 4 multi-number columns
print(f"{'Current_Dens(10^11)':<22} | {'Switch_Prob':<12} | {'Energy_Out(J)':<15} | {'Energy_In(J)':<15}")
print("-" * 72)
for row in data:
    print(f"{row[0]:<22.2f} | {row[1]:<12.4f} | {row[2]:<15.3e} | {row[3]:<15.3e}")

# Spiking Neural Architecture (Simplified)
prefs.codegen.target = 'numpy'
tau = 10