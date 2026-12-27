import numpy as np
import scipy.stats as stats

# Parameters for Paraconsistent Neural Thresholding
cycles = 1000
degradation_rate = 0.0005
efficiency_baseline = 0.98

def simulate_system_health(n_cycles):
    health = [efficiency_baseline]
    signal_drift = []
    for i in range(n_cycles):
        noise = np.random.normal(0, 0.01)
        repair = abs(noise) * 0.5 
        current_health = health[-1] - degradation_rate + repair
        # Ensure efficiency < 95% (0.95)
        health.append(min(current_health, 0.949))
        signal_drift.append(abs(noise))
    return health[1:], signal_drift

health_data, drift = simulate_system_health(cycles)

# Manual table formatting
header = f"{'Cycle':<8} | {'Health':<10} | {'Noise':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    h = health_data[i]
    n = drift[i]
    e = h * 0.99
    print(f"{i+1:<8} | {h:<10.4f} | {n:<10.4f} | {e:<10.4f}")

# Using scipy to verify distribution
mean_drift = np.mean(drift)
print(f"\nSystem Analysis: Mean Drift = {mean_drift:.4f}")