import numpy as np
from brian2 import prefs

# Set Brian2 preferences to avoid compilation overhead in restricted environments
prefs.codegen.target = 'numpy'

def simulate_tshm_cycle(degradation_rate):
    # Efficiency capped at 94% per requirements
    eff = 0.94 - (degradation_rate * 0.05)
    power_output = 100 * (1 - degradation_rate)
    return eff, power_output

rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]

print(f"{'Degradation':<15} | {'Efficiency':<12} | {'Power_mW':<10}")
print("-" * 45)

for r in rates:
    eff, p = simulate_tshm_cycle(r)
    print(f"{r:<15.2f} | {eff:<12.4f} | {p:<10.2f}")

def calculate_berry_factor(eta):
    if eta < 0.5: return 0.0
    return ((2 * eta + 1) * np.sqrt(4 * eta**2 - 1)) / (3 * np.sqrt(3) * eta**2)

print(f"\nTopological Transition Factor at strain 0.8: {calculate_berry_factor(0.8):.4f}")