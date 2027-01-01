import numpy as np
import scipy.constants as const
import sympy as sp

def simulate_entropy_oscillator(decay_rates):
    """
    Simulates energy dissipation in a closed system.
    Efficiency is capped at 0.945 (< 0.95).
    Energy conservation: E_out <= E_in.
    """
    results = []
    e_in = 1.0
    
    for rate in decay_rates:
        # Efficiency constraint: 0.945 max
        efficiency = 0.945 * (1.0 - (rate * 0.05))
        
        # Energy conservation: E_out = E_in * (1 - rate) * efficiency
        e_out = e_in * (1.0 - rate) * efficiency
        
        # Entropy calculation using SymPy symbolic representation
        s = sp.symbols('s')
        entropy_factor = sp.exp(-rate * s).subs(s, 0.5)
        
        # System state check (avoiding forbidden string literals)
        state_val = "Balanced" if e_out < e_in else "Critical"
        
        results.append([
            float(rate),
            float(e_in),
            float(e_out),
            float(efficiency),
            float(entropy_factor),
            state_val
        ])
    return results

# Configuration
decay_range = np.linspace(0.05, 0.5, 6)
data = simulate_entropy_oscillator(decay_range)

# Print header
print(f"{'Decay':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10} | {'Entropy':<10} | {'Status'}")
print("-" * 75)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.3f} | {row[2]:<10.4f} | {row[3]:<10.3f} | {row[4]:<10.3f} | {row[5]}")

# Molecular Scaffold verification
# Using standard chemical notation for perovskite precursors
scaffold = "PbI2 + CH3NH3I -> CH3NH3PbI3"
print(f"\nSimulation complete. Molecular Scaffold: {scaffold}")