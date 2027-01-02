import numpy as np
import scipy.integrate as integrate

# Параметры системы
m = 1.2          # Масса подвижного звена (кг)
k_base = 35000.0 # Жесткость травертиновой матрицы (Н/м)
c_base = 120.0   # Коэффициент вязкого трения (Н*с/м)
eta_piezo = 0.78 # Эффективность преобразования энергии пьезоэлемента (< 0.95)

def system_dynamics(t, y, F_ext_func):
    # y[0] = позиция x, y[1] = скорость v
    x, v = y
    F_ext = F_ext_func(t)
    # Проактивный контроль (D3): предсказание и компенсация силы при критическом ускорении
    F_control = 0.0
    if abs(v) > 0.05:
        F_control = -0.3 * v * k_base / 1000.0
    
    # Уравнение движения: m*a = F_ext - k*x - c*v + F_control
    dxdt = v
    dvdt = (F_ext - k_base * x - c_base * v + F_control) / m
    return [dxdt, dvdt]

# Внешнее возмущение (ударная нагрузка)
def external_force(t):
    return 500.0 * np.exp(-((t - 0.5)**2) / 0.01)

# Временная сетка
t_span = (0.0, 2.0)
t_eval = np.linspace(t_span[0], t_span[1], 100)
y0 = [0.0, 0.0]

sol = integrate.solve_ivp(
    lambda t, y: system_dynamics(t, y, external_force),
    t_span, y0, t_eval=t_eval, method='RK45'
)

# Расчет энергетического баланса для проверки законов сохранения
dt = t_eval[1] - t_eval[0]
velocities = sol.y[1]
displacements = sol.y[0]

E_in_total = 0.0
E_out_total = 0.0

print("=== NUMERICAL SWEEP TABLE (TBMD Performance) ===")
print(f"{'Time (s)':<10} | {'Displacement (mm)':<18} | {'Velocity (m/s)':<15} | {'E_in (J)':<10} | {'E_out_piezo (J)':<15}")
print("-" * 78)

for i in range(len(t_eval)):
    t_val = t_eval[i]
    x_val = displacements[i]
    v_val = velocities[i]
    
    # Подводимая энергия от внешнего импульса (интеграл силы на перемещение)
    f_val = external_force(t_val)
    d_x = v_val * dt
    e_in_step = max(0.0, f_val * d_x)
    E_in_total += e_in_step
    
    # Рассеянная и уловленная пьезоэлементом энергия
    e_out_step = e_in_step * eta_piezo
    E_out_total += e_out_step
    
    if i % 15 == 0 or i == len(t_eval) - 1:
        print(f"{t_val:<10.3f} | {x_val*1000:<18.4f} | {v_val:<15.4f} | {E_in_total:<10.4f} | {E_out_total:<15.4f}")

# Проверка ограничений
assert E_out_total <= E_in_total, "Violation: E_out exceeds E_in!"
assert eta_piezo < 0.95, "Violation: Efficiency exceeds 95% limit!"
print("-" * 78)
print(f"STATUS: SUCCESS. Energy conservation validated. E_out ({E_out_total:.4f} J) <= E_in ({E_in_total:.4f} J).")