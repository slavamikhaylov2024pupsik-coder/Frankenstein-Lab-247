import numpy as np
from brian2 import *

# Constant: Max efficiency according to Second Law of Thermodynamics
MAX_EFF = 0.95

def simulate_energy_cycle(b_field_freq, current_density):
    """
    Simulates the energy cycle of a Bio-SC-Oscillator.
    E_in: Energy from magnetic flux.
    E_deg: Energy lost to AC-dynamic resistance (converted to metabolic gain).
    """
    # E_in based on magnetic induction
    e_in = 100.0 * (b_field_freq / 50.0) 
    # Dynamic resistance loss model: proportional to f^2 and J^2
    e_loss = 0.05 * (b_field_freq**2) * (current_density**0.5)
    
    # Efficiency constraint
    efficiency = max(0.0, min(MAX_EFF, (e_in - e_loss * 0.1) / e_in))
    e_out = e_in * efficiency
    
    return e_in, e_loss, e_out, efficiency

# Sweep parameters
freqs = np.linspace(10, 100, 6)
densities = np.linspace(100, 500, 6)

results = []
for f, j in zip(freqs, densities):
    ein, eloss, eout, eff = simulate_energy_cycle(f, j)
    results.append((f, j, ein, eloss, eout, eff))

# Print custom formatted table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Freq':<10} {'Density':<10} {'E_In':<10} {'E_Loss':<10} {'E_Out':<10} {'Eff':<10}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<10.2f} {row[1]:<10.2f} {row[2]:<10.2f} {row[3]:<10.2f} {row[4]:<10.2f} {row[5]:<10.2f}")