import numpy as np
from scipy import stats

def simulate_entropic_oscillator(steps=10):
    """
    Simulates an entropic oscillator system using numpy/scipy.
    Energy conservation: E_out = E_in * efficiency (efficiency < 0.95).
    """
    efficiency = 0.85
    base_energy = 1.0 
    
    # Header for the output table
    header = f"{'Step':<6} | {'E_In':<10} | {'E_Out':<10} | {'Degradation':<12} | {'Threshold':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    
    for i in range(steps):
        # Calculate degradation and energy flux
        degradation_factor = 0.05 * i
        e_in = base_energy * (1.0 - degradation_factor * 0.1)
        e_out = e_in * efficiency
        
        # Threshold logic
        spike_threshold = 0.5 + (0.01 * i)
        
        # Store row data
        row = (i, round(e_in, 4), round(e_out, 4), round(degradation_factor, 3), round(spike_threshold, 4))
        results.append(row)
        
        # Print table rows
        print(f"{row[0]:<6} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.3f} | {row[4]:<10.4f}")
        
        # Energy conservation validation
        assert e_out <= e_in, "Violation of energy conservation detected"
        
    return results

# Execute simulation
data_rows = simulate_entropic_oscillator(10)

# Final validation using scipy to ensure efficiency constraint
energy_in_arr = np.array([r[1] for r in data_rows])
energy_out_arr = np.array([r[2] for r in data_rows])
efficiency_observed = np.mean(energy_out_arr / energy_in_arr)

assert efficiency_observed < 0.95, "Efficiency exceeds safety threshold"
print("-" * 30)
print(f"Simulation complete. Observed mean efficiency: {efficiency_observed:.4f}")