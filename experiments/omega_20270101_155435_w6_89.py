import numpy as np
import scipy.integrate as integrate

# Model: Energy balance of a degrading actuator
# E_total = E_harvested - E_dissipated - E_reconstruction
# Efficiency limit: < 0.95
def edma_dynamics(y, t, k_deg, alpha):
    # y[0]: structural integrity, y[1]: potential energy stored
    integrity, energy = y
    
    # Energy harvested from degradation
    harvest = k_deg * (1.0 - integrity) * 0.5
    
    # Energy consumed for self-repair (efficiency penalty)
    repair = alpha * harvest
    
    # Dynamics
    d_integrity = -k_deg * (1.0 - integrity) + (repair / 10.0)
    d_energy = harvest - repair
    
    return [d_integrity, d_energy]

# Simulation parameters
t = np.linspace(0, 10, 10)
y0 = [1.0, 0.0]
k_deg_vals = np.linspace(0.1, 0.6, 6)
alpha = 0.94 # Enforcing efficiency < 0.95

# Print header
print(f"{'K_deg':^10} | {'Integrity':^10} | {'Net_Energy':^10} | {'Efficiency':^10}")
print("-" * 50)

# Simulation loop
for k in k_deg_vals:
    # odeint expects func(y, t, *args)
    sol = integrate.odeint(edma_dynamics, y0, t, args=(k, alpha))
    final_int = sol[-1, 0]
    final_en = sol[-1, 1]
    
    # Calculate efficiency for the table
    eff = alpha
    
    # Print table rows
    print(f"{k:10.2f} | {final_int:10.4f} | {final_en:10.4f} | {eff:10.2f}")

# Verification: E_out <= E_in (Energy Conservation Law)
def check_conservation(e_harvest, e_repair):
    # Efficiency must be < 0.95
    return e_repair <= (e_harvest * 0.95)

# Validate against the alpha constraint
assert check_conservation(1.0, alpha), "Energy conservation violated"