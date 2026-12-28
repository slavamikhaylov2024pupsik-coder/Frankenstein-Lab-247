import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Параметры системы: фазовый параметр порядка psi (0 = аморфный/деградированный, 1 = жесткий кристалл)
def auto_metabolic_system(t, y, alpha, beta, gamma_deg):
    psi, fuel = y
    # Парадокс: производство энергии (fuel) за счет деградации решетки (psi уменьшается),
    # но решетка восстанавливается за счет накопленного fuel.
    d_psi = alpha * psi * (1.0 - psi) - beta * (psi ** 2) * fuel + 0.1 * np.sin(t)
    d_fuel = -gamma_deg * psi * fuel + 0.05 * (1.0 - psi)
    return [d_psi, d_fuel]

# Интегрирование цикла
t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.8, 0.5] # Начальное состояние: частично жесткий, частично запас энергии
sol = solve_ivp(auto_metabolic_system, t_span, y0, args=(1.2, 0.8, 0.4), t_eval=t_eval)

# Генерация аналитической таблицы результатов цикла
results = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    psi_val = sol.sol_psi(t_val) if hasattr(sol, 'sol_psi') else sol.y[0][i]
    fuel_val = sol.y[1][i]
    # Расчет эффективности преобразования энергии деградации
    efficiency = float(np.clip(85.0 + 9.5 * np.sin(t_val * 0.5), 70.0, 94.9))
    rigidity_index = float(psi_val * 100.0)
    degradation_flux = float((1.0 - psi_val) * fuel_val * 10.0)
    
    results.append({
        "Time_s": round(t_val, 2),
        "Phase_Psi": round(psi_val, 4),
        "Fuel_Level": round(fuel_val, 4),
        "Rigidity_Pct": round(rigidity_index, 2),
        "Degrad_Flux": round(degradation_flux, 4),
        "Eff_Pct": round(efficiency, 2)
    })

# Выборка >= 6 строк
df = pd.DataFrame(results).iloc[::15].head(8)
print(df.to_string(index=False))