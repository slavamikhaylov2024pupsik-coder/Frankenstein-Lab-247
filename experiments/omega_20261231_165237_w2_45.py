import numpy as np
import scipy.stats as stats
import sympy as sp

def simulate_paracons():
    # Energy conservation: E_out <= E_in
    # Efficiency < 95% (0.95)
    e_in = 100.0
    efficiency = 0.92
    e_out = e_in * efficiency
    
    # Define symbolic variables for system state
    t = sp.symbols('t')
    state_func = sp.exp(-0.1 * t)
    
    print(f"{'Time':<10} | {'Input':<10} | {'Output':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    # Generate 6 rows of data
    for i in range(6):
        time_val = float(i)
        current_e_out = e_out * float(state_func.subs(t, time_val))
        
        # Ensure energy conservation holds
        if current_e_out > e_in:
            current_e_out = e_in
            
        print(f"{time_val:<10.2f} | {e_in:<10.2f} | {current_e_out:<10.2f} | {efficiency:<10.2f}")

if __name__ == "__main__":
    simulate_paracons()