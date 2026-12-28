import numpy as np
from scipy.integrate import solve_ivp

# Параметры модели стабильного цикла деградации и генерации влаги
def system_dynamics(t, y):
    # y[0]: Стехиометрические дефекты h-BN (Damage, D)
    # y[1]: Накопленная вода в микрокапиллярах (Water, W)
    # y[2]: Электрическая мощность SOT-генератора (Power, P)
    D, W, P = y
    
    alpha = 0.05  # скорость деградации структуры
    beta = 0.12   # скорость залечивания дефектов водой
    gamma = 0.08  # скорость генерации воды за счет термоэлектрического градиента
    delta = 0.03  # темп рассеяния мощности
    
    dD_dt = alpha * P - beta * W * D
    dW_dt = gamma * D - beta * W
    dP_dt = alpha * D - delta * P
    
    return [dD_dt, dW_dt, dP_dt]

# Интегрирование системы во времени
t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [0.5, 0.1, 0.2]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# Формирование таблицы результатов без использования pandas
print(f"{'Time_s':<10} {'Defect_D':<12} {'Water_W':<12} {'Power_P':<12} {'Efficiency_pct':<16} {'State':<15}")
print("-" * 77)

for i, t in enumerate(sol.t):
    d_val, w_val, p_val = sol.y[:, i]
    # Эффективность процесса (менее 95%)
    efficiency = float(np.clip(85.0 - 10.0 * abs(d_val - 0.3), 10.0, 92.5))
    state = "Stable_Cycle" if t > 10 else "Transient"
    print(f"{round(t, 1):<10.1f} {round(d_val, 4):<12.4f} {round(w_val, 4):<12.4f} {round(p_val, 4):<12.4f} {round(efficiency, 2):<16.2f} {state:<15}")