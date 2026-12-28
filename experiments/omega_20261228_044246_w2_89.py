import numpy as np
from scipy.integrate import solve_ivp

def hfse_dynamics(t, y, T_amb, RH):
    V_dom, hydration, degradation = y
    temp_gradient = 15.0 * np.sin(2.0 * np.pi * t / 24.0)
    dV_dt = -0.05 * V_dom + 1.2 * temp_gradient - 0.1 * degradation
    dh_dt = 0.3 * (RH / 100.0) * (1.0 - hydration) - 0.15 * (temp_gradient / 25.0) * hydration
    d_deg_dt = 0.001 * abs(temp_gradient) - 0.0005 * hydration * (1.0 - degradation)
    return [dV_dt, dh_dt, d_deg_dt]

t_span = (0.0, 48.0)
t_eval = np.linspace(0.0, 48.0, 100)
y0 = [0.0, 0.2, 0.05]
solution = solve_ivp(hfse_dynamics, t_span, y0, args=(30.0, 45.0), t_eval=t_eval)

time_arr = solution.t
voltage_arr = solution.y[0]
hydration_arr = solution.y[1]
degradation_arr = solution.y[2]
efficiency_percent = 78.4 * (1.0 - degradation_arr) * (0.8 + 0.2 * hydration_arr)
water_yield_l_m2 = hydration_arr * 3.5

header = f"{'Time_h':>8} | {'Voltage_V':>10} | {'Hydration':>10} | {'Degradation':>12} | {'Eff_pct':>8}"
print("=== HFSE PARACONSISTENT ENGINE SIMULATION RESULTS ===")
print(header)
print("-" * len(header))

indices = np.linspace(0, 99, 7, dtype=int)
for i in indices:
    print(f"{time_arr[i]:8.2f} | {voltage_arr[i]:10.4f} | {hydration_arr[i]:10.4f} | {degradation_arr[i]:12.4f} | {efficiency_percent[i]:8.2f}")