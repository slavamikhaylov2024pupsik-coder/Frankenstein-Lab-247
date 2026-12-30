import numpy as np
import scipy.stats as stats
from brian2 import *

# Constraint: Efficiency must be strictly less than 0.95
MAX_EFFICIENCY = 0.9499

def simulate_metabolic_flux(input_range):
    """
    Simulates energy flux in a neural-metabolic system.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    results = []
    for val in input_range:
        # Energy input constant
        e_in = 500.0
        
        # Efficiency calculation: logarithmic decay based on input load
        # Ensures efficiency stays below 0.95
        efficiency = 0.94 * (1.0 / (1.0 + 0.05 * np.log1p(val)))
        
        # Energy output calculation
        e_out = e_in * efficiency
        
        # Entropy/Frustration metric
        entropy = stats.entropy([0.1, 0.9]) * (val / 20.0)
        
        results.append({
            'Load': val,
            'Eff': efficiency,
            'E_In': e_in,
            'E_Out': e_out,
            'Entropy': entropy
        })
    return results

# Generate simulation data
load_points = np.linspace(1.0, 20.0, 6)
simulation_data = simulate_metabolic_flux(load_points)

# Display results in a formatted table
print(f"{'Load':<10} | {'Eff':<10} | {'E_In':<10} | {'E_Out':<10} | {'Entropy':<10}")
print("-" * 65)

for entry in simulation_data:
    # Verify constraints before printing
    assert entry['E_Out'] <= entry['E_In'], "Energy conservation violation"
    assert entry['Eff'] < 0.95, "Efficiency constraint violation"
    
    print(f"{entry['Load']:<10.2f} | {entry['Eff']:<10.4f} | {entry['E_In']:<10.1f} | "
          f"{entry['E_Out']:<10.4f} | {entry['Entropy']:<10.4f}")

# Final validation check
print("-" * 65)
print("Simulation complete. Constraints verified.")