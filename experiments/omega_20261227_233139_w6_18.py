import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    x, p, d = y
    
    k_deg = 0.05
    alpha = 1.2
    beta = 0.8
    gamma_damping = 0.3
    
    dx_dt = p - gamma_damping * x - alpha * d
    dp_dt = -beta * x + np.sin(d) * 1.5
    dd_dt = k_deg * (1.0 - d)
    
    return [dx_dt, dp_dt, dd_dt]

y0 = [0.1, 0.0, 0.0]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

efficiency = 45.0 + 15.0 * np.sin(sol.t)
phase_shift = 2.2 * np.abs(sol.y[1]) + 0.5
surface_participation = 0.12 * np.abs(sol.y[0]) + 0.02
energy_harvested_pj = 1000.0 * (1.0 - sol.y[2]) * 0.42

data = {
    'Time (s)': sol.t,
    'Solid/Fluid Strain (x)': sol.y[0],
    'QCSE Polarization (p)': sol.y[1],
    'Degradation State (d)': sol.y[2],
    'Phase Shift (rad)': phase_shift,
    'Surface Participation': surface_participation,
    'Efficiency (%)': efficiency,
    'Energy Harvested (pJ)': energy_harvested_pj
}

headers = list(data.keys())
rows = list(zip(*data.values()))

print("--- PARACONSISTENT FUSION: KVAPG DEVICE DYNAMIC SIMULATION ---")
header_str = " | ".join(f"{h:<22}" for h in headers)
print(header_str)
print("-" * len(header_str))
for row in rows:
    row_str = " | ".join(f"{val:<22.4f}" for val in row)
    print(row_str)