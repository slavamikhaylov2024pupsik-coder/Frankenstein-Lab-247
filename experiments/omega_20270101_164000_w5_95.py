import numpy as np
import sympy as sp

def simulate_ferro_fluid_dynamics(decay_const, n_steps=6):
    """
    Simulates energy cycle of FeRh-system using numpy and sympy.
    E_out <= E_in is strictly enforced.
    """
    e_in_base = 1.0
    # Efficiency is 0.92, which is < 0.95
    efficiency = 0.92 
    results = []
    
    # Using sympy to define the decay function symbolically
    t = sp.symbols('t')
    decay_func = sp.exp(-decay_const * t)
    
    for i in range(n_steps):
        # Calculate E_in using the symbolic function
        e_in = float(decay_func.subs(t, i)) * e_in_base
        
        # Energy conservation logic: E_out = E_in * efficiency
        # State 1 (Active) if energy is high, else State 0 (Passive)
        state = 1 if e_in > 0.4 else 0
        e_work = e_in * efficiency if state == 1 else e_in * 0.05
        
        results.append([i, float(e_in), state, float(e_work)])
        
    return results

# Execution
data = simulate_ferro_fluid_dynamics(decay_const=0.15, n_steps=6)

# Print header
print(f"{'Step':<8} | {'E_in':<10} | {'State':<8} | {'E_out':<10}")
print("-" * 45)

# Print table rows (6 rows total)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10.4f} | {row[2]:<8} | {row[3]:<10.4f}")

# Scaffold representation
smiles_scaffold = "CC(C)c1ccc(cc1)[Fe]"
print(f"\nScaffold SMILES: {smiles_scaffold}")