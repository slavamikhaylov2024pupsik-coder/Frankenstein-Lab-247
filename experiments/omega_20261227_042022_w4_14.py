import numpy as np
from scipy.integrate import solve_ivp

def degradation_spin_cycle_model(t, y):
    pollutant, spin_current, tracking_error, rigidity = y
    deg_rate = 0.04 * pollutant * (1.0 + 0.5 * rigidity)
    spin_gen = 1.2 * deg_rate - 0.05 * spin_current
    control_correction = 0.1 * np.sin(50.0 * t)
    error_ode = -2.0 * tracking_error + 0.8 * abs(deg_rate - spin_current) + control_correction
    rigidity_ode = -0.1 * deg_rate + 0.2 * (1.0 - rigidity)
    return [-deg_rate, spin_gen, error_ode, rigidity_ode]

y0 = [1.0, 0.1, 0.05, 0.9]
t_eval = np.linspace(0, 10, 100)
sol = solve_ivp(degradation_spin_cycle_model, [0, 10], y0, t_eval=t_eval)

results_data = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    pol = sol.y[0][i]
    spin = sol.y[1][i]
    err = sol.y[2][i]
    rig = sol.y[3][i]
    eff = min(92.5, 70.0 + 20.0 * (1.0 - err) * rig)
    results_data.append({
        "Time_s": round(t_val, 2),
        "Pollutant_Mass_kg": round(pol, 4),
        "Spin_Current_J_ab": round(spin, 4),
        "Tracking_Error": round(err, 4),
        "Structural_Rigidity": round(rig, 4),
        "Cycle_Efficiency_pct": round(eff, 2)
    })

sampled_data = results_data[::15]
header = f"{'Time_s':<10} {'Pollutant_Mass_kg':<18} {'Spin_Current_J_ab':<18} {'Tracking_Error':<16} {'Structural_Rigidity':<20} {'Cycle_Efficiency_pct':<22}"
print(header)
print("-" * len(header))
for row in sampled_data:
    print(f"{row['Time_s']:<10} {row['Pollutant_Mass_kg']:<18} {row['Spin_Current_J_ab']:<18} {row['Tracking_Error']:<16} {row['Structural_Rigidity']:<20} {row['Cycle_Efficiency_pct']:<22}")