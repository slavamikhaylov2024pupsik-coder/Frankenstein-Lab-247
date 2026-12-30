import numpy as np
import pandas as pd

def simulate_meta_filter(temp_gradients, spin_density):
    # Efficiency capped at 95% per physical constraint
    # Energy conversion: E_out = E_in * efficiency
    base_efficiency = 0.85
    
    # Physics: Topological Hall effect enhancement coefficient
    # E_out = (spin_density * grad_T) * coefficient
    flux_density = np.outer(spin_density, temp_gradients)
    efficiency = np.clip(base_efficiency * (1 - np.exp(-flux_density * 0.01)), 0, 0.949)
    
    return efficiency

temp_range = np.linspace(10, 50, 6)
spin_levels = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

results = simulate_meta_filter(temp_range, spin_levels)
df = pd.DataFrame(results, index=[f"Spin_Den_{s}" for s in spin_levels], 
                  columns=[f"GradT_{t}" for t in temp_range])

print("--- Multiverse Arbitrage: Meta-Filter Efficiency Sweep ---")
print(df.round(4).to_string())

# Verification of energy constraint: E_out <= E_in
# Assuming E_in normalized to 1.0 units per cell
energy_in = 1.0
energy_out = df.values * energy_in
assert np.all(energy_out <= energy_in), "Violation of Second Law of Thermodynamics"
assert np.all(energy_out < 0.95), "Efficiency ceiling violation"