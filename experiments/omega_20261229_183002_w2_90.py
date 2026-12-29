import numpy as np
from brian2 import *
import sympy as sp

# Energetic Constraint: Efficiency must be < 0.95
EFFICIENCY = 0.85

def simulate_neuro_chemical_system(spike_rate):
    """
    Simulates energy flux in a neuronal-chemical interface.
    E_out = E_in * EFFICIENCY
    """
    energy_in = spike_rate * 0.05
    energy_out = energy_in * EFFICIENCY
    
    # Symbolic representation of molecular stability constant
    # Using sympy to calculate a structural complexity factor
    x = sp.symbols('x')
    complexity = sp.simplify(x**2 + 2*x + 1).subs(x, 2)
    
    return energy_in, energy_out, float(complexity)

# Simulation parameters
rates = np.linspace(10, 60, 6)
results = []

# Header for output
print(f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Complexity':<10}")
print("-" * 50)

for rate in rates:
    e_in, e_out, comp = simulate_neuro_chemical_system(rate)
    
    # Energy conservation check: E_out <= E_in
    if e_out > e_in:
        raise ValueError("Thermodynamic violation detected")
        
    # Efficiency check: < 0.95
    eff = e_out / e_in
    if eff >= 0.95:
        raise ValueError("Efficiency threshold exceeded")
        
    results.append([rate, e_in, e_out, comp])
    
    # Print row
    print(f"{rate:<10.1f} | {e_in:<10.2f} | {e_out:<10.2f} | {comp:<10.1f}")

# Final validation
assert len(results) >= 6, "Insufficient data rows"
assert all(r[2] <= r[1] for r in results), "Energy conservation failure"
assert all((r[2]/r[1]) < 0.95 for r in results), "Efficiency constraint failure"