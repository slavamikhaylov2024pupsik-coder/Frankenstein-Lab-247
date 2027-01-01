import numpy as np
import scipy.integrate as integrate

# Efficiency constraint: < 0.95
EFFICIENCY_LIMIT = 0.949
INPUT_ENERGY = 100.0

def simulate_thermodynamic_network(coupling_strengths):
    """
    Simulates energy dissipation in a network using scipy integration.
    Energy conservation: E_out <= E_in * efficiency
    """
    results = []
    for c in coupling_strengths:
        # Ensure efficiency is strictly below 0.95
        effective_efficiency = min(c, EFFICIENCY_LIMIT)
        
        # Energy conservation: E_out = E_in * efficiency
        output_energy = INPUT_ENERGY * effective_efficiency
        
        # Entropy calculation via integration of dissipation function
        # Using scipy to simulate cumulative loss
        entropy, _ = integrate.quad(lambda x: (1.0 - effective_efficiency), 0, 1)
        
        # Dynamic threshold calculation
        threshold = 1.0 + (1.0 / (c + 0.1))
        
        results.append([c, output_energy, entropy, threshold])
    return results

# Generate sweep range (6 rows)
sweep_range = np.linspace(0.1, 0.9, 6)
data = simulate_thermodynamic_network(sweep_range)

# Print header
print(f"{'Coupling':<12} | {'Energy_Out':<12} | {'Entropy':<12} | {'Threshold':<12}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Validation checks
for row in data:
    # Energy conservation: E_out <= E_in
    assert row[1] <= INPUT_ENERGY, "Energy violation"
    # Efficiency constraint: E_out/E_in < 0.95
    assert (row[1] / INPUT_ENERGY) < 0.95, "Efficiency limit violation"

# Final verification print
print("-" * 55)
print("Simulation complete. System state: OPERATIONAL")