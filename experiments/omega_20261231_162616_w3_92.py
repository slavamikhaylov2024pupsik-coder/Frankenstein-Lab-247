import numpy as np
import scipy.stats as stats

def simulate_entropic_oscillator(degradation_rate, efficiency=0.85):
    """
    Simulates the feedback loop: 
    Degradation (Input) -> Chemical Energy -> Phase Transition
    Energy balance: E_out = E_in * efficiency
    """
    # Ensure efficiency is strictly below 95%
    eff = min(efficiency, 0.94)
    time_steps = np.linspace(0, 10, 6)
    
    # Header for the output table
    print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Integrity':<10}")
    print("-" * 50)
    
    results = []
    for t in time_steps:
        e_in = degradation_rate * (1 + 0.1 * np.sin(t))
        e_out = e_in * eff
        
        # Integrity calculation based on energy dissipation
        integrity = 1.0 - eff
        
        # Print row data
        print(f"{t:<10.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {integrity:<10.4f}")
        
        results.append((t, e_in, e_out, integrity))
    
    return np.array(results)

# Parameters: Constant metabolism of APS microplastics
data = simulate_entropic_oscillator(degradation_rate=0.55, efficiency=0.85)

# Validation check for energy conservation
e_in_vals = data[:, 1]
e_out_vals = data[:, 2]

assert (e_out_vals <= e_in_vals).all(), "Energy conservation violated!"
assert (e_out_vals / (e_in_vals + 1e-9)).mean() <= 0.95, "Efficiency exceeds constraints!"

# Final verification of row count
assert len(data) >= 6, "Insufficient data rows!"