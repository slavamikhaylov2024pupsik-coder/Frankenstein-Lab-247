import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, k_deg, k_rec, eta):
    # y[0]: E_stored (Stored degradation energy)
    # y[1]: E_optical (Optical phase-shift field energy)
    E_stored, E_optical = y
    
    # Energy conservation: dE_total/dt = (1-eta) * k_rec * E_stored
    # Efficiency constraint: eta < 0.95
    dE_stored_dt = k_deg * E_optical - k_rec * E_stored
    dE_optical_dt = eta * k_rec * E_stored - k_deg * E_optical
    
    return [dE_stored_dt, dE_optical_dt]

# Parameters for Paraconsistent Fusion Cycle
k_deg_val = 0.15
k_rec_val = 0.20
eta_val = 0.85 # Strict adherence to efficiency < 0.95

t_span = (0.0, 50.0)
t_eval = np.linspace(t_span[0], t_span[1], 7) 
y0 = [1.0, 0.5]

solution = solve_ivp(system_dynamics, t_span, y0, args=(k_deg_val, k_rec_val, eta_val), t_eval=t_eval)

# Manual table construction to avoid pandas dependency
header = f"{'Time':>8} | {'E_Stored':>12} | {'E_Optical':>12} | {'Total_E':>12} | {'Efficiency':>10}"
separator = "-" * len(header)

print("=== PARACONSISTENT FUSION DYNAMICS SWEEP ===")
print(header)
print(separator)

total_energies = solution.y[0] + solution.y[1]
for i in range(len(solution.t)):
    row = f"{solution.t[i]:8.2f} | {solution.y[0][i]:12.4f} | {solution.y[1][i]:12.4f} | {total_energies[i]:12.4f} | {eta_val:10.2f}"
    print(row)

# Verification logic
assert np.all(total_energies <= (y0[0] + y0[1])), "Energy conservation violated: E_out > E_in"
assert np.all(eta_val < 0.95), "Efficiency limit violated"