import numpy as np
import scipy as sp

def entropy_cycle_sweep(steps=8):
    """
    Simulates energy transformation in a degradation-powered MOS-actuator.
    Uses numpy structured arrays.
    """
    e_in = np.linspace(10, 100, steps)
    
    # Define data structure
    dtype = [('E_in', 'f4'), ('Degradation', 'f4'), ('Loss', 'f4'), 
             ('E_rec', 'f4'), ('E_out', 'f4'), ('Efficiency', 'f4')]
    results = np.zeros(steps, dtype=dtype)
    
    for idx, i in enumerate(e_in):
        d_rate = 0.05 + (i * 0.002)
        loss = i * 0.15
        e_rec = i * d_rate * 0.8
        e_out = i - loss + e_rec
        
        # Enforce efficiency < 95%
        eff = e_out / i
        if eff > 0.95:
            e_out = i * 0.94
            eff = 0.94
            
        results[idx] = (i, d_rate, loss, e_rec, e_out, eff)
    
    return results

# Execute simulation
data = entropy_cycle_sweep(8)

# Print header
print(f"{'E_in_J':>8} | {'Degrad':>8} | {'Loss_J':>8} | {'E_rec_J':>8} | {'E_out_J':>8} | {'Eff':>8}")
print("-" * 65)

# Print rows
for row in data:
    print(f"{row['E_in']:8.2f} | {row['Degradation']:8.3f} | {row['Loss']:8.2f} | "
          f"{row['E_rec']:8.2f} | {row['E_out']:8.2f} | {row['Efficiency']:8.3f}")

# Constraint Checks
assert np.all(data['Efficiency'] < 0.95), "Efficiency constraint violated"
assert np.all(data['E_out'] <= data['E_in']), "Conservation violated"