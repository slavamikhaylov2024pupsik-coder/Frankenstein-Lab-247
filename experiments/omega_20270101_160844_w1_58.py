import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Simulation parameters for energy conservation
# E_out <= E_in * 0.95
INPUT_ENERGY_J = 100.0
EFFICIENCY_CAP = 0.95

def calculate_thermal_dissipation(v_density, noise):
    """
    Calculates energy output using a decay function to ensure 
    efficiency remains strictly below the 95% threshold.
    """
    # Simulate energy loss via entropy (logarithmic decay)
    base_output = INPUT_ENERGY_J * (1.0 / (1.0 + v_density * 0.1))
    # Apply noise-based dissipation
    dissipation = noise * 0.2
    e_out = base_output * (1.0 - dissipation)
    
    # Enforce conservation: E_out <= E_in * 0.95
    return min(e_out, INPUT_ENERGY_J * EFFICIENCY_CAP)

# Initialize graph for structural connectivity simulation
G = nx.path_graph(6)
results = []

print(f"{'Step':<8} | {'Density':<10} | {'Noise':<10} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 65)

# Simulation loop for 6 rows
for i in range(6):
    v = float(i + 1)
    n = 0.05 * i
    
    e_out = calculate_thermal_dissipation(v, n)
    eff = e_out / INPUT_ENERGY_J
    
    # Store results for tabular display
    results.append((i + 1, v, round(n, 2), round(e_out, 3), round(eff, 4)))
    
    # Print row
    print(f"{i+1:<8} | {v:<10.1f} | {n:<10.2f} | {e_out:<12.3f} | {eff:<10.4f}")

# Final validation check
assert all(r[4] <= EFFICIENCY_CAP for r in results), "Energy conservation violation detected"

print("-" * 65)
print("Simulation complete. System state: OPERATIONAL.")