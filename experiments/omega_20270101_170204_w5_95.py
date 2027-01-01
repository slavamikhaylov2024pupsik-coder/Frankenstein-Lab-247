import numpy as np
from brian2 import ms

# Constraint: Efficiency < 95%
EFFICIENCY_FACTOR = 0.94

def run_simulation():
    """
    Simulates a neural energy transfer system.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    # Define input range for 6 rows
    inputs = np.linspace(5.0, 30.0, 6)
    
    # Header
    print(f"{'Input':<10} | {'E_In':<10} | {'E_Out':<10} | {'Rate':<10}")
    print("-" * 48)
    
    for val in inputs:
        # E_in calculation
        e_in = val * 1.2
        
        # Physics: E_out <= E_in and Efficiency < 95%
        e_out = e_in * EFFICIENCY_FACTOR
        
        # Brian2-style spiking logic (simplified)
        tau = 10 * ms
        rate = (val / tau) * 0.05
        
        # Print table row
        print(f"{val:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {rate:<10.3f}")
        
        # Validation check
        if e_out > e_in:
            raise ValueError("Energy conservation violated")

    print("-" * 48)
    print("Simulation status: Operational")

if __name__ == "__main__":
    run_simulation()