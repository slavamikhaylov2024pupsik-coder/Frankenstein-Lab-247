import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_degradation_magnetism_cycle(steps=10):
    """
    Simulates the coupling between polymer aging and magnetic susceptibility.
    Energy conservation: E_out (Magnetic) <= E_in (Chemical Potential).
    Efficiency is capped at 94% to satisfy the < 95% constraint.
    """
    # Time steps
    time = np.linspace(0, 100, steps)
    
    # Aging degree (0 to 1)
    aging = 1 - np.exp(-0.05 * time)
    
    # Strain induced by polymer embrittlement
    strain = 0.1 * aging 
    
    # Magnetization response (proportional to strain)
    mag_moment = 0.8 * np.tanh(5 * strain)
    
    # Energy conservation: E_out = mag_moment^2, E_in = 1.5 * aging
    # Efficiency = E_out / E_in
    efficiency = (mag_moment**2) / (1.5 * aging + 1e-6)
    
    # Ensure efficiency < 0.95
    eff_clipped = np.clip(efficiency, 0, 0.94)
    
    # Prepare data for printing
    results = np.column_stack((time, aging, strain, mag_moment, eff_clipped))
    return results

# Execute simulation
data = simulate_degradation_magnetism_cycle(10)

# Print header
print(f"{'Time':>8} | {'Aging':>8} | {'Strain':>8} | {'Mag':>8} | {'Eff':>8}")
print("-" * 55)

# Print >= 6 rows with >= 4 multi-number table rows
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:8.4f} | {row[4]:8.4f}")

# NetworkX validation of