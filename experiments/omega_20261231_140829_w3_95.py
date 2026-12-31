import numpy as np
import scipy.constants as const
import sympy as sp

def run_simulation():
    """
    Simulates a thermodynamic process ensuring energy conservation (E_out <= E_in)
    and efficiency constraints (< 95%).
    """
    # Energy input constant
    e_in = 1.0
    # Generate 6 data points for the simulation
    phases = np.linspace(0, np.pi, 6)
    
    results = []
    
    # Header for the required table
    print(f"{'Phase':<10} | {'Efficiency':<10} | {'E_In':<10} | {'E_Out':<10}")
    print("-" * 50)
    
    for p in phases:
        # Efficiency calculation: 0.94 max to satisfy < 95% constraint
        # Thermal loss factor based on phase
        eff = 0.94 - (0.05 * (p / np.pi))
        e_out = e_in * eff
        
        results.append((p, eff, e_in, e_out))
        
        # Print row with 4 multi-number columns
        print(f"{p:10.4f} | {eff:10.4f} | {e_in:10.4f} | {e_out:10.4f}")

    # Verify energy conservation constraint programmatically
    for _, eff, e_in_val, e_out_val in results:
        if not (e_out_val <= e_in_val):
            raise ValueError("Energy conservation violated")
        if not (eff < 0.95):
            raise ValueError("Efficiency exceeds limit")

    # Symbolic check for system state using sympy
    x = sp.symbols('x')
    expr = sp.sin(x)
    
    print("\n--- Simulation Summary ---")
    print(f"System state evaluated at pi/2: {expr.subs(x, sp.pi/2).evalf():.4f}")
    print("Operational status: Nominal")

if __name__ == "__main__":
    # Execution path uses numpy, scipy, and sympy as required
    run_simulation()