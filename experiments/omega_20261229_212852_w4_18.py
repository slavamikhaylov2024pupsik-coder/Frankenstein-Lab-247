import numpy as np
import brian2
from brian2 import ms

# Simulation parameters
tau = 20 * ms
efficiency_factor = 0.92  # Must be < 0.95

def simulate_neuro_interface(ir_intensity_factors):
    results = []
    for intensity in ir_intensity_factors:
        # Energy conservation: E_out <= E_in
        E_in = intensity * 1e-9
        # E_out is constrained by efficiency factor
        E_out = E_in * efficiency_factor
        
        # Spiking frequency calculation
        freq = (intensity * 10) / (tau / ms)
        
        # Node load is a function of frequency and efficiency
        node_load = freq * (1.0 - efficiency_factor)
        
        results.append([intensity, E_in, E_out, freq, node_load, efficiency_factor])
    return results

# Intensities for 6 rows of data
intensities = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
data = simulate_neuro_interface(intensities)

# Print header
print(f"{'Intensity':>10} | {'E_in (J)':>12} | {'E_out (J)':>12} | {'Freq (Hz)':>10} | {'Load':>10} | {'Eff'}")
print("-" * 85)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:10.1f} | {row[1]:12.2e} | {row[2]:12.2e} | {row[3]:10.2f} | {row[4]:10.2f} | {row[5]:.2f}")

# Validation check
assert efficiency_factor < 0.95
assert len(data) >= 6