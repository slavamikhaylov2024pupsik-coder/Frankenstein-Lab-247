import numpy as np
from scipy.integrate import solve_ivp

def degradation_fluidity_model(t, y):
    rigidity, fluidity, phase = y
    
    k_deg = 0.05
    k_hard = 0.12
    
    d_rigidity = -k_deg * rigidity + k_hard * fluidity * np.cos(phase)
    d_fluidity = k_deg * rigidity - 0.08 * fluidity
    d_phase = 0.5 * rigidity - 0.2 * fluidity
    
    return [d_rigidity, d_fluidity, d_phase]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
y0 = [1.0, 0.2, 0.0]

sol = solve_ivp(degradation_fluidity_model, t_span, y0, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    eff = float(85.0 + 5.0 * np.sin(sol.t[i] * 0.2))
    results.append({
        "Time_s": round(sol.t[i], 2),
        "Rigidity_A": round(sol.y[0][i], 4),
        "Fluidity_nonA": round(sol.y[1][i], 4),
        "Phase_Shift_rad": round(sol.y[2][i], 4),
        "Efficiency_pct": round(eff, 2)
    })

print(f"{'Time_s':<10} | {'Rigidity_A':<12} | {'Fluidity_nonA':<14} | {'Phase_Shift_rad':<16} | {'Efficiency_pct':<15}")
print("-" * 75)
for row in results:
    print(f"{row['Time_s']:<10.2f} | {row['Rigidity_A']:<12.4f} | {row['Fluidity_nonA']:<14.4f} | {row['Phase_Shift_rad']:<16.4f} | {row['Efficiency_pct']:<15.2f}")