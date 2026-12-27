import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_adpwe_cycle():
    # Параметры системы: деградация vs канализация энергии
    # Состояние: [Degradation Level (D), Waveguide Efficiency (W), Power Output (P), Structural Rigidity (R)]
    def system_dynamics(t, y):
        D, W, P, R = y
        # Физическое противоречие: жесткость падает от деградации, но эффективность каналов растет
        dD_dt = 0.05 * (1.0 - D) - 0.02 * W * D # Деградация подпитывается мощностью
        dW_dt = 0.3 * D * (1.0 - W) - 0.1 * W # Канализация зависит от накопленной деградации
        dP_dt = 0.8 * W * (1.0 - P) - 0.15 * P # Генерация энергии из канализации
        dR_dt = -0.04 * dD_dt + 0.02 * (1.0 - R) # Жесткость инверсно связана с деградацией
        return [dD_dt, dW_dt, dP_dt, dR_dt]

    y0 = [0.1, 0.05, 0.0, 0.95]
    t_span = (0, 100)
    t_eval = np.linspace(0, 100, 7) # 7 точек для таблицы >= 6 строк
    
    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)
    
    results = []
    for i in range(len(sol.t)):
        time = sol.t[i]
        D, W, P, R = sol.y[:, i]
        # Эффективность системы (ограничена < 95%)
        efficiency = min(91.5, float(P * 90.0 + W * 4.0))
        results.append((time, D, W, P, R, efficiency))
        
    return results

data = simulate_adpwe_cycle()

print("Time(s) | Degradation(D) | Waveguide(W) | Power(P) | Rigidity(R) | Efficiency(%)")
print("-" * 75)
for row in data:
    print(f"{row[0]:6.1f}  | {row[1]:13.4f} | {row[2]:12.4f} | {row[3]:8.4f} | {row[4]:11.4f} | {row[5]:12.2f}")