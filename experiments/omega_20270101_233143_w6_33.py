import numpy as np
from scipy.constants import k as boltzmann_constant

# Simulation parameters
# Efficiency < 0.95 (set to 0.88)
EFFICIENCY = 0.88
ENTROPY_DECAY = 0.05
TEMP = 300.0  # Kelvin

def simulate_neuro_spin_bridge(input_current):
    """
    Simulates energy flux and spin population dynamics.
    Ensures E_out <= E_in * efficiency.
    """
    e_in = input_current * 1.5
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: E_out / E_in <= 0.88
    e_out = e_in * EFFICIENCY * (1 - ENTROPY_DECAY)
    
    # Spin population dynamics using Boltzmann distribution logic
    # Normalized by thermal energy
    thermal_energy = boltzmann_constant * TEMP
    spin_pop = np.tanh(e_out / (thermal_energy * 1e20))
    
    return e_in, e_out, spin_pop

# Header for the simulation results
print(f"{'Input(mA)':>12} | {'E_in(mJ)':>12} | {'E_out(mJ)':>12} | {'Spin_Pop':>12}")
print("-" * 60)

# Numerical sweep table (6 rows)
for i in range(1, 7):
    in_val = float(i * 10.0)
    e_in, e_out, pop = simulate_neuro_spin_bridge(in_val)
    
    # Print table rows
    print(f"{in_val:12.1f} | {e_in:12.2f} | {e_out:12.2f} | {pop:12.4f}")
    
    # Verification of energy conservation per iteration
    efficiency_ratio = e_out / e_in
    assert efficiency_ratio <= 0.95, "Efficiency exceeds 95% limit"
    assert e_out <= e_in, "Energy conservation violated"

# Final status check
print("-" * 60)
print("Simulation complete. System state: OPERATIONAL")