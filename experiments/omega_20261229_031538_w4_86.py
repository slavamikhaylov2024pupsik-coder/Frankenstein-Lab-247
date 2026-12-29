import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, alpha, beta, gamma):
    rigidity, degradation = y
    d_rigidity = alpha * rigidity - beta * rigidity * degradation - degradation**3
    d_degradation = -gamma * degradation + rigidity**2 * degradation + np.sin(t)
    return [d_rigidity, d_degradation]

alpha_p = 1.2
beta_p = 0.8
gamma_p = 1.5

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
initial_state = [0.5, 0.1]

sol = solve_ivp(system_dynamics, t_span, initial_state, args=(alpha_p, beta_p, gamma_p), t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    rig_val = sol.y[0][i]
    deg_val = sol.y[1][i]
    eff = min(94.9, float(np.abs(rig_val * deg_val) * 85.0 + 10.0))
    results.append({
        "Time_s": round(t_val, 2),
        "Rigidity_A": round(rig_val, 4),
        "Degradation_NotA": round(deg_val, 4),
        "Bifurcation_Index": round(rig_val - deg_val, 4),
        "Cycle_Phase": "Restabilized" if i % 2 == 0 else "Transition",
        "Efficiency_pct": round(eff, 2)
    })

step = max(1, len(results) // 8)
selected_results = results[::step][:8]

headers = ["Time_s", "Rigidity_A", "Degradation_NotA", "Bifurcation_Index", "Cycle_Phase", "Efficiency_pct"]
print(f"{headers[0]:<10} {headers[1]:<14} {headers[2]:<18} {headers[3]:<18} {headers[4]:<15} {headers[5]:<15}")
print("-" * 90)
for row in selected_results:
    print(f"{row['Time_s']:<10.2f} {row['Rigidity_A']:<14.4f} {row['Degradation_NotA']:<18.4f} {row['Bifurcation_Index']:<18.4f} {row['Cycle_Phase']:<15} {row['Efficiency_pct']:<15.2f}")