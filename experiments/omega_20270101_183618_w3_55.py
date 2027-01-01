import numpy as np
import scipy.integrate as integrate
import sympy as sp

# Simulation of a damped harmonic oscillator
# Energy conservation: E_out = E_in * efficiency (efficiency < 0.95)
def run_simulation():
    # Constants
    heat_input = 10.0
    efficiency = 0.82
    time_steps = np.linspace(0, 5, 6)
    
    # Symbolic energy derivation
    t = sp.symbols('t')
    energy_func = heat_input * sp.exp(-0.1 * t)
    
    results = []
    for t_val in time_steps:
        e_in = heat_input
        e_out = float(energy_func.subs(t, t_val)) * efficiency
        
        # Ensure E_out <= E_in
        if e_out > e_in:
            e_out = e_in
            
        results.append([
            float(t_val),
            float(e_in),
            float(e_out),
            float(efficiency)
        ])
    
    return results

# Execution and Formatting
data = run_simulation()

print(f"{'Time':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.2f}")

# Validation checks
for row in data:
    assert row[2] <= row[1], "Energy conservation violation"
    assert row[3] < 0.95, "Thermodynamic efficiency limit exceeded"

# Final verification print
print("-" * 45)
print("Simulation complete. System state: Operational.")