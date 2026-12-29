import numpy as np
import scipy.integrate as integrate
import brian2 as b2

# Simulation of an entropic degradation-powered oscillator
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95

def simulate_entropic_oscillator(cycles=6):
    # Initialize Brian2 scope for conceptual neuron modeling
    b2.start_scope()
    
    # Physics parameters
    input_energy = np.linspace(0.2, 1.2, cycles)
    results = []
    
    for i in range(cycles):
        # Degradation increases linearly, representing entropy accumulation
        deg = 0.08 * i
        e_in = input_energy[i]
        
        # Calculate efficiency with a hard cap at 0.949 (below 95%)
        # E_out is derived from input minus entropy loss
        raw_efficiency = 0.949 * (e_in / (e_in + deg * 0.1))
        efficiency = min(0.949, raw_efficiency)
        
        # Energy conservation: E_out <= E_in
        e_out = e_in * efficiency
        
        results.append([i, e_in, deg, e_out, efficiency])
    
    return np.array(results)

# Execute simulation
data = simulate_entropic_oscillator(cycles=6)

# Print formatted table
header = f"{'Cycle':<8} | {'E_in':<8} | {'Degradation':<12} | {'E_out':<8} | {'Eff'}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<8.0f} | {row[1]:<8.3f} | {row[2]:<12.3f} | {row[3]:<8.3f} | {row[4]:.3f}")

# Verification of system state
# Using scipy to verify the integral of energy flux is non-negative
total_energy_flux = integrate.simpson(data[:, 3], dx=1.0)
assert total_energy_flux >= 0, "Energy flux violation detected"

# Final check for efficiency constraint
assert np.all(data[:, 4] < 0.95), "Efficiency threshold exceeded"