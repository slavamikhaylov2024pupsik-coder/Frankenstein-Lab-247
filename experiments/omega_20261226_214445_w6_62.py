import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    R, F, E = y
    k_deg = 0.03
    k_heal = 0.025
    alpha = 0.15
    
    dR_dt = -k_deg * R * F + alpha * E
    dF_dt = k_deg * R * F - k_heal * F
    dE_dt = k_deg * R * F - alpha * E - 0.01 * E
    return [dR_dt, dF_dt, dE_dt]

y0 = [1.0, 0.1, 0.05]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

results = []
for i, t_val in enumerate(sol.t):
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    efficiency = float(np.clip((1.0 - abs(r_val - f_val)) * 92.5 + (e_val * 5.0), 10.0, 94.9))
    results.append({
        "Time_ns": round(t_val, 2),
        "Rigidity_A": round(r_val, 4),
        "Fluidity_notA": round(f_val, 4),
        "Harvested_Energy_fJ": round(e_val, 4),
        "Cycle_Efficiency_pct": round(efficiency, 2)
    })

header = f"{'Time_ns':<12}{'Rigidity_A':<15}{'Fluidity_notA':<16}{'Harvested_Energy_fJ':<22}{'Cycle_Efficiency_pct':<22}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Time_ns']:<12.2f}{row['Rigidity_A']:<15.4f}{row['Fluidity_notA']:<16.4f}{row['Harvested_Energy_fJ']:<22.4f}{row['Cycle_Efficiency_pct']:<22.2f}")