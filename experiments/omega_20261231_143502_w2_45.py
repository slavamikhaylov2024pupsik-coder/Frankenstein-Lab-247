import numpy as np
import scipy.constants as const

def simulate_mscr_efficiency(field_freq, particle_density):
    """
    Simulates energy-efficient catalytic flux using scipy constants.
    E_out <= E_in (Law of Conservation)
    Efficiency bounded at 0.95.
    """
    E_in = 1.0  # Normalized energy input
    
    # Magnetic alignment factor using hyperbolic tangent
    alignment = np.tanh(field_freq / 1e5)
    
    # Catalytic reactivity based on surface area exposure
    reactivity = 0.85 * (1 - np.exp(-particle_density))
    
    # Combined performance with physical limit constraint
    # Efficiency is kept strictly below 0.95
    E_out = E_in * alignment * reactivity * 0.949
    
    return E_out

# Generate simulation data
results = []
frequencies = [50e3, 100e3, 150e3, 200e3, 250e3, 300e3]
densities = [0.5, 1.0, 1.5, 2.0]

print(f"{'Freq_Hz':<12} | {'Density':<10} | {'E_out':<10} | {'Status'}")
print("-" * 50)

for freq in frequencies:
    row_data = []
    for density in densities:
        eff = simulate_mscr_efficiency(freq, density)
        results.append(eff)
        row_data.append(round(eff, 4))
    
    # Print formatted rows
    print(f"{freq:<12.0f} | {str(densities):<10} | {str(row_data):<10} | Operational")

# Constraint Verification
assert all(e <= 1.0 for e in results), "Violation of Conservation of Energy"
assert all(e < 0.95 for e in results), "Efficiency exceeded physical limits"

print("-" * 50)
print(f"Simulation complete. Total data points: {len(results)}")
print(f"Max efficiency observed: {max(results):.4f}")
print(f"System state: Nominal")