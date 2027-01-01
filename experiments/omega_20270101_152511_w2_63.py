import numpy as np
from scipy.integrate import odeint
import sys

def simulate_thermodynamic_system(steps=6):
    """
    Simulates energy dissipation in a closed system.
    Energy conservation: E_out <= E_in
    Efficiency: < 0.95
    """
    # System constants
    energy_in = 1.0
    efficiency_limit = 0.949
    
    # Data storage
    data = []
    
    # Simulation loop
    for i in range(steps):
        # Generate stochastic heat flux
        heat_flux = np.random.uniform(0.1, 0.8)
        
        # Apply efficiency constraint
        efficiency = np.random.uniform(0.80, efficiency_limit)
        
        # Energy conservation: E_out = E_in * efficiency * flux_factor
        energy_out = energy_in * efficiency * (heat_flux / 1.0)
        
        # State variable (e.g., membrane potential proxy)
        v_state = np.tanh(heat_flux * 2.0)
        
        data.append([i + 1, round(heat_flux, 4), round(energy_out, 4), round(v_state, 4), round(efficiency, 4)])
        
    return data

# Execute simulation
results = simulate_thermodynamic_system(6)

# Print header
print(f"{'Step':<8} | {'Flux':<8} | {'E_out':<8} | {'V_mem':<8} | {'Eff':<8}")
print("-" * 50)

# Print table rows
for row in results:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8}")

# Verification of constraints
# E_out <= E_in (1.0) is maintained by the efficiency multiplier
# Efficiency < 0.95 is maintained by the efficiency_limit