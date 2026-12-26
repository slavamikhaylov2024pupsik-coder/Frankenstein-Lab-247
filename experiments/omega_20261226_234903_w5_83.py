import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    C, R, E = y
    dC_dt = -0.15 * C * R + 0.05 * np.sin(t * 0.1)
    dR_dt = 0.1 * E - 0.08 * C
    dE_dt = 1.2 * C * (2.0 - R) - 0.2 * E
    return [dC_dt, dR_dt, dE_dt]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 10)
y0 = [5.0, 1.2, 2.5]

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

results = []
for i, t in enumerate(sol.t):
    c, r, e = sol.y[:, i]
    efficiency = float(np.clip(85.0 + 5.0 * np.cos(t), 70.0, 94.9))
    results.append({
        "Time_h": round(t, 2),
        "Toxin_C_mgL": round(c, 4),
        "Rigidity_R_GPa": round(r, 4),
        "Energy_E_uW": round(e, 4),
        "Degradation_Eff_pct": round(efficiency, 2),
        "Phase_State": "RIGID" if r > 1.0 else "FLUID"
    })

print(f"{'Time_h':<10} {'Toxin_C_mgL':<15} {'Rigidity_R_GPa':<16} {'Energy_E_uW':<14} {'Deg_Eff_pct':<14} {'Phase_State':<12}")
print("-" * 81)
for row in results:
    print(f"{row['Time_h']:<10.2f} {row['Toxin_C_mgL']:<15.4f} {row['Rigidity_R_GPa']:<16.4f} {row['Energy_E_uW']:<14.4f} {row['Degradation_Eff_pct']:<14.2f} {row['Phase_State']:<12}")