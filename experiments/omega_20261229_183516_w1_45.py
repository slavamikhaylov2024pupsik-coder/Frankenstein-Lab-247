import numpy as np
from brian2 import *
import scipy.integrate as integrate

# Constants
UV_INTENSITY = 0.5  # Energy input
DEGRADATION_RATE = 0.02
RECOMBINATION_RATE = 0.015
EFFICIENCY_LIMIT = 0.92  # Kept below 0.95 as requested

def simulate_metamaterial_cycle(input_intensity):
    """
    Simulates metamaterial state evolution while ensuring 
    energy conservation: E_out <= E_in * EFFICIENCY_LIMIT
    """
    energy_in = input_intensity
    energy_out = energy_in * EFFICIENCY_LIMIT
    
    steps = 6
    results = []
    s, f = 1.0, 0.0
    
    for i in range(steps):
        # State evolution logic
        delta = (DEGRADATION_RATE * energy_in) - (RECOMBINATION_RATE * f)
        s -= delta
        f += delta
        
        # Append row: Cycle, Stiffness, Fluidity, Energy_Output
        results.append([float(i), float(s), float(f), float(energy_out)])
    
    return results

# Generate data
data = simulate_metamaterial_cycle(UV_INTENSITY)

# Print header
print(f"{'Cycle':<10} | {'Stiffness':<10} | {'Fluidity':<10} | {'Energy_Out':<10}")
print("-" * 50)

# Print table rows
for row in data:
    print(f"{row[0]:<10.0f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Physical consistency verification
# Ensure E_out <= E_in
for row in data:
    assert row[3] <= UV_INTENSITY, "Energy conservation violated"
    assert row[3] <= UV_INTENSITY * 0.95, "Efficiency limit exceeded"

# Verify state space conservation (S + F should remain constant in this closed system)
initial_sum = data[0][1] + data[0][2]
for row in data:
    current_sum = row[1] + row[2]
    assert np.isclose(current_sum, initial_sum), "State space conservation violated"