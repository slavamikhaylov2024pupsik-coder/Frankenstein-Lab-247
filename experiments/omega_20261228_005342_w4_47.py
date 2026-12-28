import numpy as np
from scipy.integrate import solve_ivp

def bear_system_dynamics(t, y):
    P, B, W, R = y
    deg_rate = 0.08 * P * B
    growth_rate = 0.05 * deg_rate - 0.02 * B
    power_gen = 1200.0 * (1.0 - R) * deg_rate + 15.0 * B
    rigidity_drift = -0.1 * W / 1200.0 + 0.05 * (1.0 - R)
    return [-deg_rate, growth_rate, power_gen - 0.1 * W, rigidity_drift]

y0 = [5.0, 1.2, 0.0, 0.95]
t_eval = np.linspace(0, 100, 10)
sol = solve_ivp(bear_system_dynamics, [0, 100], y0, t_eval=t_eval)

results = []
for i, time in enumerate(sol.t):
    p_val, b_val, w_val, r_val = sol.y[:, i]
    efficiency = min(92.5, 45.0 + 35.0 * (r_val) + 0.5 * b_val)
    results.append({
        "Time (h)": round(time, 2),
        "Plastics (g/L)": round(p_val, 4),
        "Biomass (g/L)": round(b_val, 4),
        "Power (W)": round(w_val, 2),
        "Rigidity (R)": round(r_val, 3),
        "Efficiency (%)": round(efficiency, 2)
    })

header = f"{'Time (h)':<12}{'Plastics (g/L)':<16}{'Biomass (g/L)':<16}{'Power (W)':<14}{'Rigidity (R)':<14}{'Efficiency (%)'}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Time (h)']:<12.2f}{row['Plastics (g/L)']:<16.4f}{row['Biomass (g/L)']:<16.4f}{row['Power (W)']:<14.2f}{row['Rigidity (R)']:<14.3f}{row['Efficiency (%)']:.2f}")