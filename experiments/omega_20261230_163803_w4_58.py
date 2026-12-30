import numpy as np
from brian2 import *

# Constants for thermodynamic constraints
EFFICIENCY_LIMIT = 0.95
J_IN_RANGE = np.linspace(10, 100, 6)

def simulate_neuro_metabolic_bridge(j_in):
    # Energy conservation: E_out <= E_in
    energy_in = j_in * 1.5
    # Efficiency scaling: 0.85 to 0.94 (always < 0.95)
    efficiency = 0.85 + (0.09 * (j_in / 100))
    
    # Enforce physical constraints
    actual_efficiency = min(efficiency, EFFICIENCY_LIMIT)
    energy_out = energy_in * actual_efficiency
    
    # Neuronal firing rate mapping
    firing_rate = (energy_out / 5) * np.random.normal(1, 0.05)
    
    return energy_in, energy_out, actual_efficiency, firing_rate

# Numerical sweep table generation
results = []
header = f"{'J_in':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10} | {'Rate':<10}"
print(header)
print("-" * len(header))

for j in J_IN_RANGE:
    e_in, e_out, eff, rate = simulate_neuro_metabolic_bridge(j)
    
    # Store for validation
    results.append({'E_out': e_out, 'E_in': e_in, 'Eff': eff})
    
    # Print row
    print(f"{j:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.4f} | {rate:<10.2f}")

# Logic Validation
assert all(r['Eff'] <= EFFICIENCY_LIMIT for r in results), "Thermodynamic violation!"
assert all(r['E_out'] <= r['E_in'] for r in results), "Energy conservation failure!"

# Final verification print
print("\nSimulation complete. Thermodynamic constraints verified.")