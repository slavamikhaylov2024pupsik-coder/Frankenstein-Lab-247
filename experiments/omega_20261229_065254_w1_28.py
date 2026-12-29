import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_bnta_system():
    # Параметры модели BNTA (Biomimetic Neuro-TRIP Actuator)
    # Состояние: [Деформация x (fluid/rigid), Накопленная деградация d, Мышечный потенциал EMG v]
    
    def bnta_dynamics(t, y):
        x, d, v = y
        # Параконсистентная связь жесткости (A) и текучести (non-A)
        # Деградация d питает генерацию энергии, но снижает жесткость
        dx_dt = -0.5 * x + 1.2 * v - 0.3 * d * np.sign(x)
        dd_dt = 0.05 * abs(dx_dt) - 0.01 * d  # Медленная деградация с элементами самовосстановления
        dv_dt = -2.0 * v + 0.8 * np.sin(t) + 0.1 * abs(dx_dt) # EMG-моделирование
        return [dx_dt, dd_dt, dv_dt]

    y0 = [0.1, 0.05, 0.0]
    t_span = (0, 20)
    t_eval = np.linspace(t_span[0], t_span[1], 10)
    
    sol = solve_ivp(bnta_dynamics, t_span, y0, t_eval=t_eval)
    
    # Расчет показателей эффективности для таблицы
    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        x_val, d_val, v_val = sol.y[0][i], sol.y[1][i], sol.y[2][i]
        
        # Эффективность преобразования энергии деградации (ограничена < 95%)
        efficiency = min(92.5, 45.0 + 35.0 * abs(x_val) - 15.0 * d_val + 5.0 * abs(v_val))
        power_gen = max(0.1, 12.5 * abs(x_val) * (1.0 - d_val))
        phase_state = "Fluid-Rigid Fusion" if abs(x_val) > 0.05 else "Static Stable"
        
        results.append({
            "Time (s)": round(t_val, 2),
            "Deformation (x)": round(x_val, 4),
            "Degradation (d)": round(d_val, 4),
            "EMG Intention (v)": round(v_val, 4),
            "Power Gen (mW)": round(power_gen, 3),
            "Efficiency (%)": round(efficiency, 2),
            "Phase State": phase_state
        })
        
    return results

data = simulate_bnta_system()

# Вывод таблицы с >= 6 строками
print(f"{'Time (s)':<10} | {'Deform':<8} | {'Degrad':<8} | {'EMG (v)':<8} | {'Power(mW)':<10} | {'Eff (%)':<8} | {'Phase State':<20}")
print("-" * 88)
for row in data:
    print(f"{row['Time (s)']:<10} | {row['Deformation (x)']:<8} | {row['Degradation (d)']:<8} | {row['EMG Intention (v)']:<8} | {row['Power Gen (mW)']:<10} | {row['Efficiency (%)']:<8} | {row['Phase State']:<20}")