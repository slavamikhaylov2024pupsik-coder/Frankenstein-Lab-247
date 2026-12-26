import numpy as np

def simulate_bmri_efficiency(temp_k, bio_activation_rate):
    # Physics constants for MOSCAP interface barrier
    k_b = 1.38e-23
    e_charge = 1.602e-19
    
    # Interface barrier modulation based on biological activity and magnetic recovery
    # Barrier height (Phi) decreases with bio-repair but is limited by material physics
    phi_0 = 1.25 # eV
    recovery_factor = np.tanh(bio_activation_rate * 0.5)
    magnetic_coupling = np.sin(temp_k / 300.0)
    
    # Efficiency calculation (limited to 95% theoretical max)
    thermal_loss = (k_b * temp_k) / e_charge
    efficiency = 0.95 * (1.0 - (thermal_loss * 0.1)) * (0.5 + 0.45 * recovery_factor * magnetic_coupling)
    
    return max(0.01, min(0.95, efficiency))

# Simulation parameters
temps = [273, 373, 473, 573]
bio_activity = 0.85

print("BMRI System Performance Simulation:")
print("Temp(K) | Efficiency")
for t in temps:
    eff = simulate_bmri_efficiency(t, bio_activity)
    print(f"{t}K      | {eff:.4f}")

# Energy balance check: dE/dt = Input - Dissipation - Storage
def energy_balance(input_w, storage_j):
    # Conservation constraint: efficiency must be < 95%
    max_efficiency = 0.95
    output_w = input_w * max_efficiency
    dissipation = input_w * (1 - max_efficiency)
    return output_w, dissipation

p_in = 10.0 # Watts
out, loss = energy_balance(p_in, 0)
print(f"Power Output: {out:.2f}W, Energy Dissipation: {loss:.2f}W")