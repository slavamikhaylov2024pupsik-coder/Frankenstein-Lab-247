import numpy as np
from scipy import stats

def simulate_system(n_samples=6):
    kb, t = 1.38e-23, 300
    header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Noise_J':<12} | {'Sync':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(1, n_samples + 1):
        degradation = 0.05 * i  
        thermal_noise = (kb * t) * (1 + degradation)
        efficiency = 90.0 - (degradation * 10.0)
        sync = 1 - (degradation * 0.1)
        
        print(f"{i:<10} | {degradation:<12.2f} | {thermal_noise:<12.2e} | {sync:<10.2f} | {efficiency:<10.2f}")
        results.append(efficiency)
    return results

eff_data = simulate_system()

def get_molecular_state(cycles):
    mass = 20 * 12.01 + 10 * 1.008
    return mass * (1 - 0.001 * cycles)

print(f"\nFinal Stable Mass State: {get_molecular_state(6):.2f} Da")