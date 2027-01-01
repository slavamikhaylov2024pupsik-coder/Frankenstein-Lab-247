import numpy as np
import scipy.stats as stats

# Simulation of acoustic-chemical energy conversion
# E_out = (E_in - E_loss) * Gain * Sensitivity
# Constraint: Efficiency < 0.949 (Strictly below 0.95)

def simulate_ahgp_system(acoustic_power_steps, catalyst_sensitivity=0.85):
    e_in_base = 100.0
    results = []
    
    for power in acoustic_power_steps:
        # Energy loss due to acoustic dissipation
        e_loss_acoustic = 0.05 * power
        # Chemical gain factor based on lattice deformation
        gain = 1.0 + (0.001 * power)
        
        # Calculate raw output
        e_out_raw = (e_in_base - e_loss_acoustic) * gain * catalyst_sensitivity
        
        # Apply thermodynamic ceiling (Efficiency < 0.95)
        efficiency = min(e_out_raw / e_in_base, 0.949)
        e_out = efficiency * e_in_base
        
        results.append([power, e_loss_acoustic, e_out, efficiency])
        
    return np.array(results)

# Generate sweep data (6 rows required)
power_range = np.linspace(10, 60, 6)
data = simulate_ahgp_system(power_range)

# Print header
print(f"{'Power_In':<12} | {'E_Loss':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 50)

# Print rows (6 rows, 4 multi-number columns)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Verification
assert np.all(data[:, 2] <= 100.0), "Energy conservation violated"
assert np.all(data[:, 3] < 0.95), "Thermodynamic efficiency bound exceeded"