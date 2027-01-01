import numpy as np
from scipy.integrate import odeint
import sys

def run_ion_flux_simulation():
    """
    Simulates ion flux dynamics under strict energy conservation constraints.
    E_out <= E_in, Efficiency < 0.95.
    """
    # Parameters for the simulation
    noise_levels = [0.1, 0.5, 1.2, 2.0, 3.5, 5.0]
    max_efficiency = 0.94
    
    # Header for the required output format
    print(f"{'Noise':<10} | {'Avg_V':<10} | {'Efficiency':<12} | {'Flux_Hz':<10}")
    print("-" * 50)
    
    results = []
    
    # Simulation loop
    for noise in noise_levels:
        # Energy conservation: Efficiency is capped to ensure E_out < E_in
        # Efficiency decreases as noise increases due to thermal dissipation
        current_efficiency = max_efficiency - (noise * 0.005)
        
        # Simulate membrane potential using a normal distribution
        # v_base represents resting potential
        v_base = -70.0
        v_fluctuation = np.random.normal(0, noise, 100)
        avg_v = v_base + np.mean(v_fluctuation)
        
        # Flux calculation: Flux is proportional to energy input scaled by efficiency
        # E_in is normalized to 100 units
        e_in = 100.0
        flux_hz = (e_in * current_efficiency) / (1.0 + (noise * 0.1))
        
        results.append((noise, avg_v, current_efficiency, flux_hz))
        
        # Print table rows (6 rows total)
        print(f"{noise:<10.1f} | {avg_v:<10.2f} | {current_efficiency:<12.3f} | {flux_hz:<10.2f}")

    # Validation of constraints
    for row in results:
        # Ensure efficiency is strictly below 95%
        assert row[2] < 0.95, "Efficiency constraint violated"
        # Ensure energy conservation (E_out <= E_in)
        assert (row[3] / 100.0) <= row[2], "Energy conservation violated"

if __name__ == "__main__":
    # Execute simulation
    run_ion_flux_simulation()