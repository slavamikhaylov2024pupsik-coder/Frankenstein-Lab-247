import numpy as np

# Simulation of Signal-to-Noise Ratio (SNR) in ACNI concrete matrix
# Efficiency drops due to electrode displacement and biological signal drift

def simulate_acni_performance(hours):
    # Base signal strength
    base_signal = 100.0
    # Drift coefficient due to muscle fatigue and interface degradation
    drift_rate = 0.04
    # Self-healing factor of Roman concrete composite
    healing_factor = 0.012
    
    # Calculate performance over time
    time_array = np.arange(0, hours, 1)
    # Efficiency calculation: Signal attenuation
    efficiency = base_signal * np.exp(-(drift_rate - healing_factor) * time_array)
    
    # Cap at 95% maximum efficiency according to physics constraint
    efficiency = np.clip(efficiency, 0, 95.0)
    
    return time_array, efficiency

hours_test = 24
t, eff = simulate_acni_performance(hours_test)

print("Time(h) | System Efficiency(%)")
for i in range(0, hours_test, 6):
    print(f"{t[i]:7d} | {eff[i]:.2f}")

# Physics validation: Energy conservation check
# E_out = E_in * efficiency_ratio
def energy_check(input_joules, efficiency_percent):
    return input_joules * (efficiency_percent / 100.0)

print(f"Energy throughput at 24h: {energy_check(1000, eff[23]):.2f} J")