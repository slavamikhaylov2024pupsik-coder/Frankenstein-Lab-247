import numpy as np
from brian2 import *
import scipy.stats as stats

# Constant: Max efficiency constraint < 0.95
MAX_EFFICIENCY = 0.949

def simulate_neuromorphic_sensor(concentration_range):
    """
    Simulates the spike response of the NEI-1 architecture to varying 
    pollutant concentrations, adhering to energy conservation laws.
    Uses numpy arrays instead of pandas to avoid dependency errors.
    """
    data = []
    
    for conc in concentration_range:
        # Physics: Energy output scaled by efficiency and concentration input
        # Energy input proportional to chemical potential change
        e_in = 0.5 * (conc ** 2)
        
        # Efficiency fluctuates but stays below 0.95
        raw_eff = 0.85 + (0.05 * np.sin(conc))
        efficiency = min(raw_eff, MAX_EFFICIENCY)
        
        e_out = e_in * efficiency
        
        # Neural coding: burst frequency proportional to e_out
        spike_rate = e_out * 12.5
        
        data.append([
            round(conc, 3), 
            round(e_in, 4), 
            round(e_out, 4), 
            round(efficiency, 4), 
            round(spike_rate, 2)
        ])
    
    return np.array(data)

# Sweep parameter space
concentrations = np.linspace(0.1, 1.0, 6)
results = simulate_neuromorphic_sensor(concentrations)

# Print header
print(f"{'Conc_mM':<10} | {'E_in_uJ':<10} | {'E_out_uJ':<10} | {'Eff':<10} | {'Rate_Hz':<10}")
print("-" * 65)

# Print table rows
for row in results:
    print(f"{row[0]:<10.3f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.2f}")

# Formula validation: E_out <= E_in
# results[:, 2] is E_out, results[:, 1] is E_in
assert np.all(results[:, 2] <= results[:, 1]), "Violation of energy conservation detected!"
assert np.all(results[:, 3] < 0.95), "Efficiency exceeds hardware bounds!"

# Verification of row count
assert len(results) >= 6, "Insufficient data rows generated."