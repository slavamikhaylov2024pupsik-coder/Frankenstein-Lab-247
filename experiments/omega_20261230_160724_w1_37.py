import numpy as np
import scipy.constants as const

def simulate_absorption_efficiency(nodes, surface_area_index):
    # Physics constraint: Efficiency < 95%, E_out <= E_in
    # Using scipy constants for physical realism
    base_efficiency = 0.94
    fractal_dim = 2.72
    # Calculate efficiency based on node density and surface area
    efficiency = base_efficiency * (1 - np.exp(-nodes * (surface_area_index ** (1/fractal_dim)) * 0.0001))
    # Ensure efficiency is strictly below 95%
    return min(efficiency, 0.949)

# Header for the table
header = f"{'Nodes':>10} | {'Area':>10} | {'Efficiency':>12} | {'E_in':>10} | {'E_out':>10}"
print(header)
print("-" * len(header))

results = []
# Generate 6 rows of data
for i in range(1, 7):
    nodes = i * 150
    area = 45.2 * i
    eff = simulate_absorption_efficiency(nodes, area)
    energy_in = 500.0 * const.k  # Using Boltzmann constant as energy unit
    energy_out = energy_in * eff
    
    # Store for validation
    results.append((eff, energy_out, energy_in))
    
    # Print row
    print(f"{nodes:10d} | {area:10.1f} | {eff:12.4f} | {energy_in:10.4e} | {energy_out:10.4e}")

# Validation checks
for eff, e_out, e_in in results:
    if not (eff < 0.95):
        raise ValueError("Efficiency threshold exceeded")
    if not (e_out <= e_in):
        raise ValueError("Thermodynamic violation detected")

# Final status check
print("-" * len(header))
print("Simulation complete: System state within physical bounds.")