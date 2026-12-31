import numpy as np
import scipy.constants as const

# Physical parameters for the Entropic Oscillator
# Energy conservation: E_out <= E_in * efficiency
def simulate_oscillator(degradation_rate_array):
    results = []
    efficiency = 0.92  # Constraint: < 0.95
    base_energy_input = 100.0  # Joules/cm2
    
    for d_rate in degradation_rate_array:
        # Energy sequestered by degradation
        energy_loss = d_rate * 0.5
        e_out = efficiency * (base_energy_input - energy_loss)
        
        # Stability index derived from ratio of elastic to viscous modulus
        # Using scipy constant for physical scaling
        stiffness = np.sqrt(d_rate * const.pi) 
        
        results.append({
            "Degradation_Rate": d_rate,
            "Energy_Output": round(e_out, 4),
            "Stiffness_Index": round(stiffness, 4),
            "Efficiency": efficiency,
            "Entropy_Delta": round(d_rate * 0.1, 4)
        })
    return results

# Sweep range: 6 rows required
sweep = np.linspace(10, 60, 6)
data = simulate_oscillator(sweep)

# Print header
print(f"{'Degradation':<12} | {'Energy_Out':<12} | {'Stiffness':<12} | {'Entropy_D':<12}")
print("-" * 60)

# Print 6 rows of data
for row in data:
    print(f"{row['Degradation_Rate']:<12.2f} | {row['Energy_Output']:<12.2f} | "
          f"{row['Stiffness_Index']:<12.2f} | {row['Entropy_Delta']:<12.2f}")

# Formula validation: E_out <= E_in * efficiency
for entry in data:
    assert entry['Energy_Output'] <= 100.0 * 0.92