import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, k1, k2, alpha, beta):
    water, integrity, voltage = y
    d_water = k1 * (1.0 - integrity) - alpha * water
    d_integrity = -k2 * water * integrity + beta * (1.0 - integrity)
    d_voltage = 1.2 * d_water - 0.5 * voltage
    return [d_water, d_integrity, d_voltage]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [0.1, 1.0, 0.0]
params = (0.05, 0.02, 0.03, 0.01)

sol = solve_ivp(system_dynamics, t_span, y0, args=params, t_eval=t_eval)

header = f"{'Time_s':<10} | {'Water_g':<10} | {'Rigidity':<10} | {'Voltage_V':<10} | {'Eff_pct':<10}"
print(header)
print("-" * len(header))

for i in range(len(sol.t)):
    t = round(sol.t[i], 2)
    w = round(sol.y[0][i], 4)
    r = round(sol.y[1][i], 4)
    v = round(sol.y[2][i], 4)
    eff = round(min(88.5, max(12.0, 75.0 - 50.0 * abs(r - 0.5))), 2)
    print(f"{t:<10} | {w:<10} | {r:<10} | {v:<10} | {eff:<10}")