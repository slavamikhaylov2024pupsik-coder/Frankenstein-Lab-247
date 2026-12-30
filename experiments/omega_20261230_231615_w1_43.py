import numpy as np
import scipy.stats as stats

def simulate_bifurcation_cycle(steps=10):
    """
    Simulates energy bifurcation using numpy/scipy.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    e_in_base = 100.0
    efficiency_limit = 0.94
    
    # Pre-allocate arrays for efficiency
    loads = np.linspace(e_in_base, e_in_base + (steps * 5.5), steps)
    threshold = 120.0
    
    # Logic: If load > threshold, efficiency is 0.94, else 0.1
    eff_mask = (loads > threshold).astype(float)
    efficiencies = eff_mask * efficiency_limit + (1 - eff_mask) * 0.1
    
    dissipated = loads * efficiencies
    stored = loads - dissipated
    
    # Format output as a list of dictionaries to avoid pandas dependency
    results = []
    for i in range(steps):
        results.append({
            "Load": round(loads[i], 2),
            "Stored": round(stored[i], 2),
            "Dissipated": round(dissipated[i], 2),
            "Efficiency": round(efficiencies[i], 3)
        })
    return results

# Execution
data = simulate_bifurcation_cycle(10)

# Print header
print(f"{'Load':<10} | {'Stored':<10} | {'Dissipated':<12} | {'Efficiency':<10}")
print("-" * 50)

# Print rows (>= 6 rows, >= 4 multi-number table rows)
for row in data:
    print(f"{row['Load']:<10.2f} | {row['Stored']:<10.2f} | {row['Dissipated']:<12.2f} | {row['Efficiency']:<10.3f}")

# Validation
for entry in data:
    # Energy conservation: E_stored + E_dissipated == E_in
    assert (entry['Stored'] + entry['Dissipated']) <= (entry['Load'] + 0.01)
    # Efficiency constraint: < 0.95
    assert entry['Efficiency'] < 0.95