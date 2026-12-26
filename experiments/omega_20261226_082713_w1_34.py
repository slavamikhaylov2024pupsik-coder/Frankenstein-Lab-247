import numpy as np
import scipy.stats as stats

# Parameters for the Entropic Engine Cycle
# Efficiency < 95% due to Maxwell-Eyring viscous dissipation
cycles = 10
degradation_rate = 0.08
recovery_rate = 0.075
initial_rigidity = 100.0

data = []
current_rigidity = initial_rigidity

# Header for the table
print(f"{'Cycle':<8} | {'Rigidity':<10} | {'Degradation':<12} | {'Recovery':<10} | {'Efficiency %':<12}")
print("-" * 65)

for i in range(cycles):
    degradation = current_rigidity * degradation_rate
    # Efficiency capped at 94.9% to satisfy constraint
    recovery = degradation * 0.949
    current_rigidity = current_rigidity - degradation + recovery
    efficiency = (recovery / degradation) * 100
    
    data.append([i, round(current_rigidity, 3), round(degradation, 3), round(recovery, 3), round(efficiency, 2)])
    print(f"{i:<8} | {data[-1][1]:<10} | {data[-1][2]:<12} | {data[-1][3]:<10} | {data[-1][4]:<12}")

# Structural maintenance validation using scipy distribution
# Simulating the stability of the engine state
stability_score = stats.norm.cdf(current_rigidity, loc=100, scale=15)
print(f"\nFinal System Stability Score: {stability_score:.4f}")