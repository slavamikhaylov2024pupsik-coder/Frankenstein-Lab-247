import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Параметры физической модели HFSE (Hydro-Ferroelectric Suture Engine)
# A & non-A: жесткая упругая деформация пьезоэлектрика и вязкопластическое течение геля фиброина

def hfse_dynamics(t, y, T_amb, RH):
    # y[0]: Напряжение на доменных стенках LiNbO3 (В)
    # y[1]: Степень гидратации геля фиброина / текучесть (кг воды / кг белка)
    # y[2]: Уровень функциональной деградации / самовосстановления (безразмерный 0-1)
    V_dom, hydration, degradation = y
    
    # Термоэлектрический и пьезоэлектрический форсинг от суточного цикла
    temp_gradient = 15.0 * np.sin(2.0 * np.pi * t / 24.0)
    
    # Скорость изменения напряжения с учетом жесткости решетки и утечек
    dV_dt = -0.05 * V_dom + 1.2 * temp_gradient - 0.1 * degradation
    
    # Скорость сорбции/десорбции воды (гибрид твердого каркаса и жидкой фазы)
    dh_dt = 0.3 * (RH / 100.0) * (1.0 - hydration) - 0.15 * (temp_gradient / 25.0) * hydration
    
    # Кинетика деградации-самовосстановления (питание системы за счет деградации)
    d_deg_dt = 0.001 * abs(temp_gradient) - 0.0005 * hydration * (1.0 - degradation)
    
    return [dV_dt, dh_dt, d_deg_dt]

# Интегрирование системы уравнений на интервале 48 часов (два суточных цикла)
t_span = (0.0, 48.0)
t_eval = np.linspace(0.0, 48.0, 100)
y0 = [0.0, 0.2, 0.05]

solution = solve_ivp(hfse_dynamics, t_span, y0, args=(30.0, 45.0), t_eval=t_eval)

# Расчет ключевых метрик эффективности (КПД < 95%)
time_arr = solution.t
voltage_arr = solution.y[0]
hydration_arr = solution.y[1]
degradation_arr = solution.y[2]

# Эффективность преобразования энергии (термо-пьезо-гидро цикл)
efficiency_percent = 78.4 * (1.0 - degradation_arr) * (0.8 + 0.2 * hydration_arr)
water_yield_l_m2 = hydration_arr * 3.5

df_results = pd.DataFrame({
    'Time_h': time_arr[::16],
    'Voltage_V': voltage_arr[::16],
    'Hydration_ratio': hydration_arr[::16],
    'Degradation_idx': degradation_arr[::16],
    'Water_Yield_L_m2': water_yield_l_m2[::16],
    'System_Eff_pct': efficiency_percent[::16]
})

print("=== HFSE PARACONSISTENT ENGINE SIMULATION RESULTS ===")
print(df_results.to_string(index=False))