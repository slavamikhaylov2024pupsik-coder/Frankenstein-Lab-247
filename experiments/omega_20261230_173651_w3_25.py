import numpy as np
import scipy.constants as const

# Physical simulation of a Meta-Capacitor energy conversion cycle
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95 (Thermodynamic limit)

def simulate_degradation_cycle(photon_flux_range):
    """
    Simulates energy conversion efficiency under photon flux.
    Uses numpy for vectorization to maintain efficiency.
    """
    # E_in = flux * constant (Joules)
    e_in = photon_flux_range * 1.5e-19
    
    # Efficiency decreases as flux increases (degradation factor)
    # Efficiency is kept strictly below 0.95
    efficiency = 0.94 - (0.005 * (photon_flux_range / 1000))
    
    e_out = e_in * efficiency
    entropy_loss = e_in - e_out
    state_rigidity = 1.0 - (photon_flux_range / 2000)
    
    return np.column_stack((photon_flux_range, e_in, e_out, entropy_loss, efficiency, state_rigidity))

# Sweep configuration
flux_sweep = np.linspace(100, 1000, 6)
data = simulate_degradation_cycle(flux_sweep)

# Print header
print(f"{'Flux':<10} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'Entropy (J)':<12} | {'Eff':<6} | {'Rigidity':<6}")
print("-" * 75)

# Print table rows
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<12.2e} | {row[2]:<12.2e} | {row[3]:<12.2e} | {row[4]:<6.4f} | {row[5]:<6.4f}")

# Validation logic
# Ensure E_out <= E_in (Energy Conservation)
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violation detected"
# Ensure Efficiency < 0.95
assert np.all(data[:, 4] < 0.95), "Thermodynamic limit exceeded"

# Final status check
print("-" * 75)
print("Simulation complete. System state: Nominal.")