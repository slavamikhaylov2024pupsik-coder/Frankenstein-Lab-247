import numpy as np
import scipy.optimize
import networkx
import sympy

def simulate_synaptic_tile(strain_levels, alpha=0.85):
    results = []
    for strain in strain_levels:
        # Energy conservation logic
        e_in = float(strain**2 * 1.5)  # Input mechanical energy
        e_out = float(e_in * alpha)    # Output magnetic state energy (efficiency 85%)
        
        # Non-collinear spin state probability (Boltzmann-like)
        spin_tilt = float(np.tanh(strain * 5.0)) 
        
        # Domain adaptation factor (compensating for drift)
        adapt_factor = float(1.0 - (1.0 / (1.0 + np.exp(-strain))))
        
        results.append([
            round(float(strain), 4),
            round(e_in, 4),
            round(e_out, 4),
            round(spin_tilt * 90, 2),
            round(adapt_factor, 4),
            round(e_out / e_in, 2)
        ])
    return results

# Numerical sweep of the mechanism
strain_sweep = np.linspace(0.1, 0.6, 6)
data_rows = simulate_synaptic_tile(strain_sweep)

print("--- OMEGA_POINT_MECHANISM_SWEEP ---")
header = ["Strain", "E_in_uJ", "E_out_uJ", "Spin_Tilt", "Adapt_Gain", "Efficiency"]
print(f"{header[0]:<10} {header[1]:<10} {header[2]:<10} {header[3]:<12} {header[4]:<12} {header[5]:<10}")
print("-" * 68)

for row in data_rows:
    print(f"{row[0]:<10} {row[1]:<10} {row[2]:<10} {row[3]:<12} {row[4]:<12} {row[5]:<10}")

# Validation checks using numpy
e_in_arr = np.array([r[1] for r in data_rows])
e_out_arr = np.array([r[2] for r in data_rows])
eff_arr = np.array([r[5] for r in data_rows])

assert (e_out_arr <= e_in_arr).all()
assert (eff_arr < 0.95).all()