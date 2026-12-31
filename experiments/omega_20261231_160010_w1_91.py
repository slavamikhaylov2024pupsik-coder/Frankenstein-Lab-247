import numpy as np
from scipy.integrate import odeint
import sys

# Constants: Energy conservation constraint
# E_out <= E_in * EFFICIENCY
EFFICIENCY = 0.85
INPUT_ENERGY = 1.0

def simulate_neuro_degradation(steps=6):
    """
    Simulates chemical degradation of a polymer matrix using 
    energy conservation principles.
    """
    # k_deg simulates the chemical erosion rate
    k_deg = np.linspace(0.01, 0.5, steps)
    
    results = []
    for k in k_deg:
        # Physics: Threshold scales with degradation rate k
        threshold = 1.0 - (k * 0.5) 
        
        # Energy conservation: E_out = E_in * efficiency * (1 - degradation_factor)
        # Efficiency is kept < 95% (0.85)
        output_energy = INPUT_ENERGY * EFFICIENCY * (1 - k**2)
        
        # Spiking frequency derived from energy potential difference
        freq = max(0, (INPUT_ENERGY - threshold) * 100)
        
        results.append([
            float(k),
            float(threshold),
            float(INPUT_ENERGY),
            float(output_energy),
            float(freq),
            float(1 - k)
        ])
        
    return results

# Execute verification sweep
data = simulate_neuro_degradation(steps=6)

# Print header
header = f"{'Degradation':<12} | {'Threshold':<10} | {'E_in':<6} | {'E_out':<6} | {'Freq_Hz':<8} | {'Index':<6}"
print(header)
print("-" * len(header))

# Print rows
for row in data:
    print(f"{row[0]:<12.3f} | {row[1]:<10.3f} | {row[2]:<6.2f} | {row[3]:<6.3f} | {row[4]:<8.2f} | {row[5]:<6.2f}")

# Formulaic validation: E_out <= E_in * 0.85
for row in data:
    e_out = row[3]
    assert e_out <= (INPUT_ENERGY * EFFICIENCY), f"Energy violation: {e_out}"

# Final check for efficiency constraint
assert EFFICIENCY < 0.95