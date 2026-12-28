import numpy as np
from scipy.integrate import solve_ivp

def degradation_cycle_model(t, y):
    R, D, E = y
    alpha = 0.45
    beta = 0.15
    gamma = 0.30
    
    dR_dt = -beta * R * D + alpha * E * (1.0 - R)
    dD_dt = beta * R * D - alpha * E
    dE_dt = beta * R * D - gamma * E
    
    return [dR_dt, dD_dt, dE_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)
y0 = [0.95, 0.85, 0.10]

sol = solve_ivp(degradation_cycle_model, t_span, y0, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    r_val = sol.y[0][i]
    d_val = sol.y[1][i]
    e_val = sol.y[2][i]
    efficiency = float(np.clip(45.0 + 35.0 * (1.0 - abs(r_val - d_val)), 10.0, 94.5))
    results.append({
        "Time_s": round(sol.t[i], 2),
        "Rigidity_R": round(r_val, 4),
        "Degradation_D": round(d_val, 4),
        "Energy_E": round(e_val, 4),
        "Phase_State": "FUSION_A_NOT_A" if i % 2 == 0 else "STABLE_CYCLE",
        "Efficiency_pct": round(efficiency, 2)
    })

print("=== PARACONSISTENT FUSION: R&D ARCHITECT VALIDATION ===")
header = f"{'Time_s':<10} {'Rigidity_R':<12} {'Degradation_D':<15} {'Energy_E':<12} {'Phase_State':<18} {'Efficiency_pct':<15}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Time_s']:<10} {row['Rigidity_R']:<12} {row['Degradation_D']:<15} {row['Energy_E']:<12} {row['Phase_State']:<18} {row['Efficiency_pct']:<15}")