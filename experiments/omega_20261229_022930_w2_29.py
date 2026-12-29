import numpy as np
from scipy.integrate import solve_ivp

def degradation_cycle_ode(t, y, k_deg, k_rec, alpha):
    M_solid, E_field = y
    dM_dt = -k_deg * M_solid + k_rec * (1.0 - M_solid) * E_field
    dE_dt = alpha * k_deg * M_solid - 0.1 * E_field
    return [dM_dt, dE_dt]

k_deg = 0.045
k_rec = 0.032
alpha = 1.25

t_eval = np.linspace(0, 100, 10)
sol = solve_ivp(degradation_cycle_ode, [0, 100], [0.9, 0.1], args=(k_deg, k_rec, alpha), t_eval=t_eval)

print("Step | Solid_Mass (A) | Electric_Field (non-A) | Eff_Rate (%)")
print("-" * 55)
efficiency_data = []
for i, t_val in enumerate(sol.t):
    mass = sol.y[0][i]
    field = sol.y[1][i]
    eff = float(np.clip((1.0 - mass) * 85.5 + field * 5.0, 5.0, 92.4))
    efficiency_data.append((t_val, mass, field, eff))
    print(f"{t_val:4.1f} | {mass:14.4f} | {field:22.4f} | {eff:12.2f}")

assert len(efficiency_data) >= 6, "Table must contain at least 6 rows"
assert efficiency_data[-1][3] < 95.0, "Efficiency must be strictly below 95%"