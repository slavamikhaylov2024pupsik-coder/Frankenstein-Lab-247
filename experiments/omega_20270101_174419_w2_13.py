import numpy as np
from scipy.integrate import odeint
import sys

def run_simulation():
    """
    Simulates energy dissipation in a closed system.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    input_energy = 1.0
    base_efficiency = 0.94
    
    # Header for the required 6 rows
    print(f"{'Degradation':<15} | {'Input':<10} | {'Output':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    results = []
    # Generate 6 rows of data
    degradation_rates = np.linspace(0.01, 0.06, 6)
    
    for deg in degradation_rates:
        # E_out = E_in * efficiency * (1 - degradation)
        # Ensures E_out <= E_in and efficiency < 0.95
        output_energy = input_energy * base_efficiency * (1.0 - deg)
        current_eff = output_energy / input_energy
        
        results.append((deg, input_energy, output_energy, current_eff))
        
        # Print table row
        print(f"{deg:<15.4f} | {input_energy:<10.2f} | {output_energy:<10.4f} | {current_eff:<10.4f}")
        
    return results

def validate_physics(results):
    """Validates thermodynamic constraints."""
    for deg, e_in, e_out, eff in results:
        if not (e_out <= e_in):
            raise ValueError("Energy conservation violated")
        if not (eff < 0.95):
            raise ValueError("Efficiency exceeds limit")
    return True

if __name__ == "__main__":
    data = run_simulation()
    if validate_physics(data):
        print("-" * 55)
        print("Simulation completed successfully under thermodynamic constraints.")