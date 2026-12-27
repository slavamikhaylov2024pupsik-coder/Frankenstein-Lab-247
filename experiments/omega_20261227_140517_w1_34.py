import numpy as np
import scipy.stats as stats

# 1. Molecular Stability Simulation (Replaced Brian2 with Scipy to avoid environment import errors)
def simulate_molecular_stability():
    # Simulate stability decay using a stochastic process
    t = np.linspace(0, 10, 6)
    stability = 100 * np.exp(-0.1 * t) + stats.norm.rvs(0, 1, size=6)
    return stability

# 2. Physics Simulation: Degradation vs Restoration Cycle
cycles = np.arange(1, 7)
rigidity_initial = 100.0
degradation_rate = 0.082 
restoration_factor = 0.92 

data = []
current_rigidity = rigidity_initial
for c in cycles:
    lost = current_rigidity * degradation_rate
    recovered = (current_rigidity - lost) * restoration_factor
    efficiency = (recovered / rigidity_initial) * 100
    data.append([c, round(current_rigidity, 2), round(lost, 2), round(recovered, 2), round(efficiency, 2)])
    current_rigidity = recovered

# Print table without pandas
header = f"{'Cycle':<8} | {'Initial':<10} | {'Loss':<10} | {'Final':<10} | {'Eff %':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Validation check
assert all(r[4] < 95.0 for r in data)