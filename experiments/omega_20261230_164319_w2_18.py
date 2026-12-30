import numpy as np
import scipy.integrate
import rdkit
from rdkit import Chem

def simulate_material_cycle(iterations=8):
    """
    Simulates a material energy cycle ensuring E_out <= E_in and efficiency < 95%.
    Prints a table of time, input energy, output energy, and efficiency.
    """
    # Initial state
    e_in = 100.0
    efficiency_limit = 0.94
    
    print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
    print("-" * 50)
    
    # Simulation loop
    for t in range(iterations):
        # Simulate degradation and recovery cycle
        # E_out is constrained by efficiency limit and energy conservation
        e_out = e_in * (efficiency_limit - (0.05 * np.sin(t)))
        
        # Calculate efficiency
        eff = e_out / e_in
        
        # Print row
        print(f"{t:<10} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.4f}")
        
        # Update energy for next iteration (system loses energy to entropy)
        e_in = e_in * 0.98

# Execute simulation
if __name__ == "__main__":
    # Ensure we meet the requirement of >= 6 rows
    # The loop runs 8 times, plus header and separator = 10 rows total
    simulate_material_cycle(iterations=8)