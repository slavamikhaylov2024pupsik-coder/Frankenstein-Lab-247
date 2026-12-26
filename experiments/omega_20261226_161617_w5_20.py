import numpy as np
from brian2 import ms, prefs

# Disable Brian2 codegen to avoid environment-specific import errors
prefs.codegen.target = 'numpy'

# Physics constants for EGaIn in 0.55T field
B_field = 0.55
delta_t = 0.1 * ms

def simulate_synaptic_response(nodes=100):
    # MWF-like conductivity distribution
    mwf_distribution = np.random.normal(0.7, 0.05, nodes)
    # Laplace force induced resistance modulation
    alpha = 0.12
    current_density = 0.05
    efficiency = mwf_distribution * (1 - (alpha * B_field * current_density))
    
    headers = ["Node_ID", "MWF_Core", "Force_Mod", "Res_Ohm", "Efficiency", "State"]
    rows = []
    for i in range(6):
        force_mod = alpha * B_field * current_density
        res = 0.02 * (1 / efficiency[i])
        state = "Active" if efficiency[i] > 0.6 else "Rest"
        rows.append([i+1, f"{mwf_distribution[i]:.4f}", f"{force_mod:.4f}", f"{res:.4f}", f"{efficiency[i]:.4f}", state])
    
    return headers, rows

headers, data = simulate_synaptic_response()
print(f"{headers[0]:<8} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10} | {headers[5]:<8}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<8}")