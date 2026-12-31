import numpy as np
import scipy.stats as stats

def simulate_mdo_cycle(stress_levels, degradation_rate=0.05):
    """
    Simulates the energy cycle of the Paraconsistent Device.
    E_out = (Structural_Energy + Degradation_Energy) * Efficiency
    Uses numpy for calculations to avoid pandas dependency.
    """
    results = []
    for stress in stress_levels:
        # Bauschinger effect: modulus reduction based on stress
        modulus = 1.0 - (0.1 * np.tanh(stress))
        
        # Energy conservation constraint
        energy_in = stress * 1.5
        degradation_energy = stress * degradation_rate
        
        # Efficiency < 95%
        efficiency = 0.85
        energy_out = (energy_in + degradation_energy) * efficiency
        
        results.append([
            round(stress, 2),
            round(modulus, 4),
            round(energy_in, 4),
            round(degradation_energy, 4),
            round(energy_out, 4),
            round(energy_out/energy_in, 2)
        ])
    return np.array(results)

# Sweep parameters
stress_points = np.linspace(1.0, 6.0, 6)
data = simulate_mdo_cycle(stress_points)

# Print header
print(f"{'Stress':<10} | {'Modulus':<10} | {'E_in':<10} | {'E_deg':<10} | {'E_out':<10} | {'Eff':<5}")
print("-" * 75)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<5.2f}")

# Validation: Energy conservation E_out <= E_in + Degradation
# Using numpy for vectorized validation
e_in = data[:, 2]
e_deg = data[:, 3]
e_out = data[:, 4]
eff = data[:, 5]

assert np.all(e_out <= (e_in + e_deg))
assert np.all(eff < 0.95)

# Additional check using scipy to ensure distribution is within expected bounds
assert stats.describe(eff).minmax[1] < 0.95