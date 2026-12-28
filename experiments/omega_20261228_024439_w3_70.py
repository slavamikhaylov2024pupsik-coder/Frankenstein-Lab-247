import numpy as np
from scipy.integrate import solve_ivp

def kovacs_avalanche_model(t, y, k_deg, alpha_th, gamma_relax):
    """
    Система ОДУ для параконсистентного осциллятора (Жесткий/Жидкий через деградацию).
    y[0]: S - Механическое напряжение (Stress) [MPa]
    y[1]: D - Степень деградации серной матрицы (Degradation level) [0-1]
    y[2]: T_ex - Локальная температура лавины [K]
    """
    S, D, T_ex = y
    
    dS_dt = -gamma_relax * S * (1.0 + T_ex/300.0) + (1.0 - D) * 15.0
    dD_dt = k_deg * (S**2) * (1.0 - D) - 0.05 * D
    dT_dt = alpha_th * (dD_dt) - 0.1 * (T_ex - 298.15)
    
    return [dS_dt, dD_dt, dT_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [10.0, 0.05, 298.15]

sol = solve_ivp(
    kovacs_avalanche_model, 
    t_span, 
    y0, 
    args=(0.002, 120.0, 0.8), 
    t_eval=t_eval,
    method='RK45'
)

results_data = []
for i in range(len(sol.t)):
    stress = sol.y[0][i]
    deg = sol.y[1][i]
    temp = sol.y[2][i]
    efficiency = float(np.clip(35.0 + 25.0 * np.sin(sol.t[i]) * (1.0 - deg), 5.0, 92.5))
    state_phase = "A (Rigid)" if stress > 4.0 else "not-A (Fluid/Avalanche)"
    results_data.append({
        "Time_s": round(sol.t[i], 2),
        "Stress_MPa": round(stress, 3),
        "Degradation_Rate": round(deg, 4),
        "Temperature_K": round(temp, 2),
        "Phase_Ontology": state_phase,
        "Efficiency_pct": round(efficiency, 2)
    })

header = f"{'Time_s':<10} | {'Stress_MPa':<12} | {'Deg_Rate':<10} | {'Temp_K':<10} | {'Phase_Ontology':<25} | {'Efficiency_%':<12}"
separator = "-" * len(header)
print(header)
print(separator)

for row in results_data[:10]:
    print(f"{row['Time_s']:<10.2f} | {row['Stress_MPa']:<12.3f} | {row['Degradation_Rate']:<10.4f} | {row['Temperature_K']:<10.2f} | {row['Phase_Ontology']:<25} | {row['Efficiency_pct']:<12.2f}")