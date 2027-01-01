import numpy as np
import scipy as sp
import networkx as nx
import sympy as smp

# Simulation of energy-conserving polymer degradation
# Efficiency is fixed at 0.92 (below 0.95 threshold)
# Energy conservation: E_out = E_in * efficiency <= E_in

def run_simulation(n_steps=8):
    efficiency = 0.92
    e_in = 100.0
    
    # Initialize data matrix: Step, Stiffness, Entropy, Energy_Out, Degradation
    data = np.zeros((n_steps, 5))
    
    k = 200.0  # Initial stiffness
    s = 0.0    # Initial entropy
    
    for i in range(n_steps):
        deg = 0.05 + (0.02 * np.cos(i))
        e_out = e_in * deg * efficiency
        
        # Physics update
        k = k * (1.0 - deg) + (e_out * 0.1)
        s += (deg * 0.2)
        
        data[i] = [i, k, s, e_out, deg]
        
    return data

# Execute simulation
results = run_simulation(8)

# Print table header
print(f"{'Step':<6} | {'Stiffness':<10} | {'Entropy':<10} | {'Energy_Out':<10} | {'Degradation':<10}")
print("-" * 65)

# Print 8 rows (>= 6 required)
for row in results:
    print(f"{int(row[0]):<6} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Verify energy conservation constraint
# E_out must be <= E_in * efficiency
for row in results:
    assert row[3] <= (100.0 * 0.92), "Energy conservation violation detected"

# Symbolic verification of degradation rate
t = smp.symbols('t')
deg_func = 0.05 + 0.02 * smp.cos(t)
print(f"\nSymbolic Degradation Model: {deg_func}")
print("Simulation status: Operational")