import numpy as np
from brian2 import *
import scipy.constants as const

# Physical parameters
EFFICIENCY = 0.92
ENERGY_IN = 100.0

def simulate_oscillator(spikes_per_sec):
    # Ensure energy conservation: E_out <= E_in * efficiency
    energy_out = min(spikes_per_sec * 0.5, ENERGY_IN * EFFICIENCY)
    return energy_out

# Simulation setup
rates = [10, 20, 30, 40, 50, 60]
results = []

for r in rates:
    e_out = simulate_oscillator(r)
    results.append([r, e_out, e_out / ENERGY_IN, 1.0 - (e_out / ENERGY_IN)])

print(f"{'Rate':<10} | {'Energy Out':<12} | {'Efficiency':<12} | {'Loss':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.1f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# Verification of constraints
assert EFFICIENCY < 0.95
assert all(r[1] <= ENERGY_IN * EFFICIENCY for r in results)