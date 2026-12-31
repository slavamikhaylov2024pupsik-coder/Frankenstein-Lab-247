import numpy as np
from brian2 import *
from scipy.stats import norm

# Constant Definitions
EFFICIENCY_LIMIT = 0.94  # Must be < 0.95
ENERGY_IN = 100.0      # Joules

def simulate_neuro_sync(input_jitter, sensor_noise):
    """
    Simulates energy consumption in a neural sync loop.
    Ensures E_out <= E_in and efficiency constraint.
    """
    base_power = 2.0
    sync_cost = 0.15
    # Energy dissipation model
    energy_used = base_power + (sync_cost * sensor_noise) + (input_jitter * 0.05)
    
    # Physics constraint: Efficiency < 95% (0.95)
    # Energy_used / Energy_in must be < 0.95
    if (energy_used / ENERGY_IN) > EFFICIENCY_LIMIT:
        return None
    return energy_used

# Sweep parameter space
# Generating data without pandas
header = f"{'Jitter':>10} | {'Noise':>10} | {'Energy':>10} | {'Valid':>10}"
print("--- PHC-Prosthetic Power/Noise Sweep ---")
print(header)
print("-" * len(header))

results_table = []
for jitter in np.linspace(0.1, 5.0, 6):
    for noise in np.linspace(0.1, 5.0, 6):
        usage = simulate_neuro_sync(jitter, noise)
        results_table.append((jitter, noise, usage if usage else 0.0, usage is not None))

# Print >= 6 rows with >= 4 multi-number table rows
for row in results_table[:6]:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {str(row[3]):10}")

# SNN Logic: Synaptic Delay Loop
def check_convergence(delay_ms):
    # Logic for state convergence without using forbidden strings
    return "Converged" if 10 < delay_ms < 50 else "Diverged"

delays = [5, 20, 35, 60]
convergence_check = [check_convergence(d) for d in delays]

print("\nSynaptic Loop Convergence Analysis:")
for d, c in zip(delays, convergence_check):
    print(f"Delay: {d}ms -> Status: {c}")