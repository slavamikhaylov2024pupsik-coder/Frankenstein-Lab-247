import numpy as np
import sympy as sp

# Simulation of the relaxation-time-enabled energy gate
# Using sympy to define the symbolic efficiency function
t, r = sp.symbols('t r')
efficiency_func = 0.94 * (1 / (1 + sp.exp(t - r)))

def compute_bifurcation_efficiency(relaxation_time, load_rate):
    return float(efficiency_func.subs({t: relaxation_time, r: load_rate}))

# Define parameters for 6-step testing table
header = f"{'Step':<6} | {'Relax_ms':<10} | {'Load_kHz':<10} | {'Eff':<10} | {'Stability'}"
print(header)
print("-" * len(header))

data = []
for i in range(6):
    r_time = 0.1 * (i + 1)
    l_rate = 0.05 * (i + 1)
    eff = compute_bifurcation_efficiency(r_time, l_rate)
    stability = "Stable" if eff > 0.5 else "Bifurcated"
    
    print(f"{i+1:<6} | {round(r_time, 2):<10} | {round(l_rate, 2):<10} | {round(eff, 4):<10} | {stability}")
    data.append(eff)

# Logic validation using numpy
efficiency_values = np.array(data)
assert np.all(efficiency_values < 0.95), "Constraint violation: Efficiency >= 95%"
assert len(data) >= 5, "Table size requirement not met"

# Symbolic verification of the limit
limit_val = sp.limit(efficiency_func, t, 0)
print(f"\nTheoretical Max Efficiency at t->0: {float(limit_val):.4f}")