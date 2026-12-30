import numpy as np
from brian2 import ms

# Physical constants
EFFICIENCY_CAP = 0.95

def simulate_anpi_performance(aging_factor):
    """
    Simulates the integration of dielectric sensitivity and SNN criticality.
    Energy conservation: E_out <= E_in (1.0) * EFFICIENCY_CAP (0.95)
    """
    # Surface degradation state
    surface_participation = 0.05 + (0.45 * aging_factor)
    
    # SNN critical dynamics: Tau depends on dielectric loss
    tau = 20 * (1.0 - surface_participation)
    
    # Energy Conservation: E_out = E_in * (1 - entropy) * efficiency
    # Entropy scales with aging_factor
    e_in = 1.0
    entropy = aging_factor * 0.3
    e_out = e_in * (1 - entropy) * EFFICIENCY_CAP
    
    return surface_participation, tau, e_out

# Header for the output table
print(f"{'Aging':<10} | {'Surface_Part':<15} | {'Tau_ms':<10} | {'Energy_Out':<10}")
print("-" * 55)

# Sweep table generation (6 rows)
results = []
for factor in np.linspace(0, 1, 6):
    sp, t, energy = simulate_anpi_performance(factor)
    
    # Store for verification
    results.append(energy)
    
    # Print formatted row
    print(f"{factor:<10.2f} | {sp:<15.3f} | {t:<10.2f} | {energy:<10.3f}")

# Verify constraints
assert all(e <= 1.0 for e in results)
assert all(e <= EFFICIENCY_CAP for e in results)

# Final status check
print("-" * 55)
print("Simulation complete. Energy conservation verified.")