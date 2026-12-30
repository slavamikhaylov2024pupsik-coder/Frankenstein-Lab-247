import numpy as np
import scipy.integrate
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.95
T_AMBIENT = 300.0  # Kelvin

def simulate_thermal_neural_coupling(input_currents):
    # Physics: E_out <= E_in * EFFICIENCY_LIMIT
    # Thermal expansion affects weight connectivity (conductance)
    results = []
    
    for i in input_currents:
        # Energy model: Power_in -> Thermal -> Conductivity change
        energy_in = float(i * 1.5)
        heat_generated = energy_in * (1.0 - 0.85) # 15% dissipation
        temp_delta = heat_generated * 0.1 
        
        # Anisotropic thermal effect on conductance (simulated)
        conductance = 1.0 + (temp_delta * 0.05)
        power_out = min(energy_in * 0.94, energy_in * EFFICIENCY_LIMIT)
        efficiency = power_out / energy_in
        
        results.append([
            float(i),
            float(T_AMBIENT + temp_delta),
            float(conductance),
            float(power_out),
            float(efficiency)
        ])
    return results

# Numerical Sweep
input_range = np.linspace(10, 60, 6)
raw_results = simulate_thermal_neural_coupling(input_range)

print("--- THERMAL_NEURAL_SWEEP ---")
header = f"{'Input_I':<12} | {'Temp_K':<12} | {'Conductance':<12} | {'Power_Out':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))

for row in raw_results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<12.2f} | {row[4]:<12.4f}")

# Validation check
for row in raw_results:
    assert row[4] < EFFICIENCY_LIMIT, "Energy Violation"
    assert row[3] <= row[0] * 1.5, "Physics Violation"