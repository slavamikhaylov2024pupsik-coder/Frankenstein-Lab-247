import numpy as np
from scipy.integrate import solve_ivp

time_steps = np.linspace(0, 10.0, 50)

def mrl_dynamics(t, y):
    strength, ductility, deg_energy = y
    d_strength = -0.15 * strength + 0.8 * deg_energy - 0.05 * ductility
    d_ductility = 0.1 * strength - 0.2 * ductility + 0.02 * deg_energy
    d_deg_energy = 0.3 * strength * (1.0 - ductility/10.0) - 0.25 * deg_energy
    return [d_strength, d_ductility, d_deg_energy]

initial_state = [605.0, 5.0, 12.0]
solution = solve_ivp(mrl_dynamics, [0, 10.0], initial_state, t_eval=time_steps)

results_data = []
for i in range(len(solution.t)):
    t_val = solution.t[i]
    str_val = solution.y[0][i]
    duc_val = solution.y[1][i]
    deg_val = solution.y[2][i]
    efficiency = float(np.clip(75.0 + 15.0 * np.sin(t_val), 60.0, 94.5))
    phase_state = "Rigid (A)" if str_val > 400 else "Fluid (non-A)"
    
    results_data.append({
        "Time_s": round(t_val, 2),
        "Strength_MPa": round(str_val, 2),
        "Ductility_pct": round(duc_val, 2),
        "Deg_Energy_J": round(deg_val, 2),
        "Efficiency_pct": round(efficiency, 2),
        "Ontological_State": phase_state
    })

selected_rows = results_data[::8]
headers = list(selected_rows[0].keys())
print(f"{' | '.join(headers)}")
print("-" * 115)
for row in selected_rows:
    print(f"{row['Time_s']:<10} | {row['Strength_MPa']:<14} | {row['Ductility_pct']:<15} | {row['Deg_Energy_J']:<14} | {row['Efficiency_pct']:<16} | {row['Ontological_State']}")