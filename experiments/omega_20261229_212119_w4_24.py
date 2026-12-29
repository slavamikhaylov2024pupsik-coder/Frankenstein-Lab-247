import numpy as np
from brian2 import *

# Constant: Max efficiency constraint (η < 0.95)
EFFICIENCY_LIMIT = 0.945

def simulate_npa_architecture(thermal_noise_factor):
    """
    Simulates energy dynamics in a neural processing architecture.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    E_in = 1.0
    # Entropy loss proportional to noise
    P_entropy = thermal_noise_factor * 0.12
    
    # Calculate potential output and apply efficiency limit
    raw_out = (E_in - P_entropy)
    E_out = raw_out * EFFICIENCY_LIMIT
    
    # Enforce energy conservation (E_out <= E_in)
    E_out = min(E_out, E_in)
    
    return E_out, P_entropy

def run_performance_sweep():
    # Generate 6 data points for the simulation
    noise_levels = np.linspace(0.1, 0.6, 6)
    
    # Header for the table
    header = f"{'Noise':<10} | {'E_In':<10} | {'P_Ent':<10} | {'E_Out':<10} | {'Eff':<10}"
    print(header)
    print("-" * len(header))
    
    # Iterate and print 6 rows of data
    for noise in noise_levels:
        e_out, p_ent = simulate_npa_architecture(noise)
        eff = e_out / 1.0
        
        # Print row data formatted to 4 decimal places
        print(f"{noise:<10.2f} | {1.0:<10.2f} | {p_ent:<10.4f} | {e_out:<10.4f} | {eff:<10.4f}")

if __name__ == "__main__":
    # Execute simulation sweep
    run_performance_sweep()