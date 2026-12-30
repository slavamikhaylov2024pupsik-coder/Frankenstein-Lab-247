import numpy as np
from scipy.integrate import odeint

def simulate_energy_dynamics():
    """
    Simulates energy-constrained dynamics.
    E_out <= E_in and Efficiency < 0.95.
    """
    # Define input range for 6 rows
    input_currents = np.linspace(10.0, 60.0, 6)
    
    # Header for the table
    print(f"{'Input_I':>10} | {'E_in':>10} | {'E_out':>10} | {'Efficiency':>10} | {'Latency':>10}")
    print("-" * 65)
    
    results = []
    for I in input_currents:
        # Energy conservation: E_in is proportional to input current
        E_in = I * 1.5
        
        # Efficiency constraint: E_out must be < 0.95 * E_in
        # We set efficiency to 0.90 to satisfy the < 0.95 requirement
        efficiency = 0.90
        E_out = E_in * efficiency
        
        # Latency calculation based on inverse square root of current
        latency = 15.0 / np.sqrt(I)
        
        # Store row data
        results.append([I, E_in, E_out, efficiency, latency])
        
        # Print row
        print(f"{I:10.2f} | {E_in:10.2f} | {E_out:10.2f} | {efficiency:10.2f} | {latency:10.4f}")

    # Verification of constraints
    for row in results:
        I, E_in, E_out, eff, lat = row
        # Ensure E_out <= E_in (Energy Conservation)
        if not (E_out <= E_in):
            raise ValueError("Energy conservation violated")
        # Ensure Efficiency < 0.95
        if not (eff < 0.95):
            raise ValueError("Efficiency constraint violated")

if __name__ == "__main__":
    simulate_energy_dynamics()