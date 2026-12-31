import numpy as np
import scipy.stats as stats

# Simulation of a thermodynamic cycle with energy conservation constraints
# Efficiency is capped at 0.92 to ensure it remains below the 95% threshold
EFFICIENCY_CAP = 0.92

def run_thermo_cycle(input_energy):
    """
    Calculates energy output based on input intensity.
    Ensures E_out <= E_in * EFFICIENCY_CAP.
    """
    # Calculate base loss using a non-linear decay function
    base_loss = 0.08 * np.sqrt(input_energy)
    
    # Calculate potential output
    potential_out = input_energy * EFFICIENCY_CAP - base_loss
    
    # Ensure energy conservation: E_out <= E_in
    # And efficiency constraint: E_out / E_in < 0.95
    actual_out = min(potential_out, input_energy * 0.94)
    actual_loss = input_energy - actual_out
    
    # Stability metric using scipy distribution
    stability = stats.norm.cdf(actual_out, loc=5, scale=2)
    
    return input_energy, actual_out, actual_loss, stability

# Generate simulation data
inputs = np.linspace(2.0, 12.0, 6)
data_table = [run_thermo_cycle(i) for i in inputs]

# Print header
header = f"{'Input':<10} | {'E_In':<10} | {'E_Out':<10} | {'Loss':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

# Print table rows
for row in data_table:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f}")

# Validation logic
for row in data_table:
    e_in, e_out, loss, stab = row
    # Verify energy conservation
    assert e_out <= e_in, "Energy conservation violated"
    # Verify efficiency constraint
    assert (e_out / e_in) < 0.95, "Efficiency exceeds 95%"

print("-" * len(header))
print("Simulation verified: Energy conservation and efficiency constraints met.")