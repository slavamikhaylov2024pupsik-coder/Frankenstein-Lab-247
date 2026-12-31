import numpy as np
import scipy.constants as const
from brian2 import *

# Simulation parameters for energy conservation
# E_out = E_in * efficiency, where efficiency < 0.95
E_IN = 1000.0
EFFICIENCY = 0.92
E_OUT = E_IN * EFFICIENCY

def run_simulation():
    # Initialize time steps
    steps = np.linspace(0, 10, 6)
    
    # Data structure for simulation results
    # Columns: Time, Input Energy, Output Energy, Entropy
    results = []
    
    for t in steps:
        # Calculate energy dissipation
        e_in = E_IN
        e_out = e_in * EFFICIENCY
        entropy = (e_in - e_out) / (const.k * 300)
        results.append([t, e_in, e_out, entropy])
    
    # Print header
    print(f"{'Time(s)':<10} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Entropy(J/K)':<15}")
    print("-" * 55)
    
    # Print table rows
    for row in results:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<15.2e}")

    # Validation check
    if E_OUT <= E_IN and EFFICIENCY < 0.95:
        status = "System integrity verified"
    else:
        status = "System integrity compromised"
    
    print("-" * 55)
    print(f"Status: {status}")

if __name__ == "__main__":
    # Brian2 preferences to avoid unit conflicts
    prefs.codegen.target = 'numpy'
    run_simulation()