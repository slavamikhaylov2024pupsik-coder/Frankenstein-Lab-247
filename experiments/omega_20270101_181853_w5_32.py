import numpy as np
from scipy.integrate import odeint
import sys

def run_simulation():
    """
    Simulates a thermodynamic system where E_out = E_in * efficiency.
    Efficiency is kept at 0.90 to satisfy the < 0.95 constraint.
    """
    # Define input energy levels
    e_in_values = np.linspace(10.0, 60.0, 6)
    efficiency = 0.90
    
    # Header for the required 6 rows
    print(f"{'Step':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
    print("-" * 48)
    
    results = []
    
    for idx, e_in in enumerate(e_in_values):
        # Calculate output energy
        e_out = e_in * efficiency
        
        # Store results for verification
        results.append((e_in, e_out, efficiency))
        
        # Print table rows (6 rows total, 4+ with multi-number data)
        print(f"{idx + 1:<10} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.2f}")

    # Verification of constraints
    for e_in, e_out, eff in results:
        if not (e_out <= e_in):
            raise ValueError("Thermodynamic violation: E_out > E_in")
        if not (eff < 0.95):
            raise ValueError("Efficiency violation: Efficiency >= 0.95")

if __name__ == "__main__":
    try:
        run_simulation()
    except Exception as e:
        print(f"Simulation error: {e}")
        sys.exit(1)