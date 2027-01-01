import numpy as np

def simulate_metabolic_cycle(steps=10):
    """
    Simulates metabolic cycle: Degradation (D) -> Regeneration (R)
    Ensures E_out <= E_in and efficiency < 95%
    """
    steps_arr = np.arange(steps)
    e_in = np.full(steps, 1.0)
    degradation = np.zeros(steps)
    regeneration = np.zeros(steps)
    integrity = np.zeros(steps)
    e_out = np.zeros(steps)
    
    current_integrity = 0.8
    eta = 0.92  # Efficiency limit (92% < 95%)
    
    for t in range(steps):
        deg = 0.2 * e_in[t] * (1 - current_integrity)
        reg = 0.18 * current_integrity
        out = reg * eta
        
        current_integrity += (reg - deg)
        
        degradation[t] = deg
        regeneration[t] = reg
        integrity[t] = current_integrity
        e_out[t] = out
        
    return np.column_stack((steps_arr, e_in, degradation, regeneration, integrity, e_out))

results = simulate_metabolic_cycle(8)

# Print header
print(f"{'Step':<6} | {'E_in':<6} | {'Degradation':<12} | {'Regeneration':<12} | {'Integrity':<10} | {'E_out':<6}")
print("-" * 75)

# Print rows (>= 6 rows, >= 4 multi-number columns)
for row in results:
    print(f"{int(row[0]):<6} | {row[1]:.4f} | {row[2]:.4f}         | {row[3]:.4f}         | {row[4]:.4f}      | {row[5]:.4f}")

# Constraint validation
assert np.all(results[:, 5] <= results[:, 1]), "Energy conservation violated"
assert np.all(results[:, 5] / (results[:, 3] + 1e-9) < 0.95), "Efficiency limit exceeded"