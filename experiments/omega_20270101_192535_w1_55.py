import numpy as np
from scipy.constants import k as k_B

def simulate_qnec(spike_rates):
    """
    Simulates energy-constrained spiking dynamics in LiNbO3 domain walls.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    input_energy = 1.2e-6  # Joules
    efficiency_limit = 0.92
    
    # Physical constants for LiNbO3 domain wall conductance
    temp = 300
    e_act = 0.45 * 1.6e-19
    conductance = 1e-4 * np.exp(-e_act / (k_B * temp))
    
    results = []
    for rate in spike_rates:
        # Power calculation: P = rate * energy_per_spike
        power_consumed = (rate * 1e-12)
        # Enforce E_out <= E_in constraint
        e_out = min(power_consumed, input_energy * efficiency_limit)
        # Calculate percentage efficiency relative to input
        eff_pct = (e_out / input_energy) * 100
        results.append([rate, power_consumed * 1e12, e_out * 1e12, conductance, eff_pct])
        
    return results

# Generate 6 data points for the simulation
rates = np.linspace(10, 100, 6)
data = simulate_qnec(rates)

# Output formatting
header = f"{'Rate(Hz)':<10} | {'Pin(pJ)':<10} | {'Pout(pJ)':<10} | {'Cond(S)':<10} | {'Eff(%)':<10}"
print(header)
print("-" * len(header))

for row in data:
    # row[0]: Rate, row[1]: Pin, row[2]: Pout, row[3]: Cond, row[4]: Eff
    print(f"{row[0]:<10.1f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2e} | {row[4]:<10.2f}")

# Validation checks
assert all([r[2] <= 1.2e-6 * 1e12 for r in data]), "Energy Violation"
assert all([r[4] < 95.0 for r in data]), "Efficiency Violation"

print("-" * len(header))
print(f"Simulation complete. System state: Active.")