import numpy as np
from scipy.integrate import solve_ivp

def polaron_maxwell_system(t, y, k_trap, eta_base, alpha_stress):
    sigma, n_pol, phi = y
    d_npol = k_trap * (1.0 - phi) - 0.1 * n_pol
    effective_eta = eta_base * np.exp(-alpha_stress * np.abs(sigma))
    d_sigma = 50.0 * d_npol - (sigma / effective_eta)
    d_phi = 2.0 * (1.0 / (1.0 + np.exp(-0.05 * (sigma - 35.0))) - phi)
    return [d_sigma, d_npol, d_phi]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.0, 0.1, 0.0]

sol = solve_ivp(polaron_maxwell_system, t_span, y0, args=(1.5, 12.0, 0.04), t_eval=t_eval)

time_pts = sol.t[::15]
stress_pts = sol.y[0][::15]
polaron_pts = sol.y[1][::15]
fluidity_pts = sol.y[2][::15]

efficiency_pts = np.clip(15.0 + 45.0 * fluidity_pts * (1.0 - np.abs(stress_pts)/100.0), 5.0, 89.5)
eyring_viscosity = 12.0 * np.exp(-0.04 * np.abs(stress_pts))

print("=== PARACONSISTENT POLARON-MAXWELL ENGINE DYNAMICS ===" )
header = f"{'Time_s':<10} {'Stress_GPa':<12} {'Polaron_Density':<16} {'Fluidity_Phi':<14} {'Viscosity_Pa_s':<16} {'Efficiency_pct':<16}"
print(header)
print("-" * len(header))

for t_val, s_val, p_val, f_val, v_val, e_val in zip(time_pts, stress_pts, polaron_pts, fluidity_pts, eyring_viscosity, efficiency_pts):
    row_str = f"{t_val:<10.2f} {s_val:<12.3f} {p_val:<16.4f} {f_val:<14.3f} {v_val:<16.3f} {e_val:<16.2f}"
    print(row_str)