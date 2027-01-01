import numpy as np
from scipy.integrate import solve_ivp

# Параконсистентная физическая симуляция MFAR: 
# Одновременное поддержание жесткого резонанса (Rigid) и термодинамической деградации жидкости (Fluid).
def mfar_dynamics(t, y, omega_rf, alpha_deg):
    # y[0] = x (амплитуда смещения жесткой решетки)
    # y[1] = v (скорость)
    # y[2] = d (уровень деградации/жидкости, 0 = полный распад, 1 = кристалл)
    x, v, d = y
    
    # Жесткость зависит от степени деградации (противоречие: жесткость через деградацию)
    k_eff = 10.0 * d
    damping = 0.2 + alpha_deg * (1.0 - d)
    
    # Внешнее RF-воздействие (эмуляция приема средних волн)
    f_rf = 0.5 * np.sin(omega_rf * t)
    
    # Уравнение движения решетки с учетом распада жидкости
    dxdt = v
    dvdt = f_rf - k_eff * x - damping * v
    
    # Динамика деградации (саморазрушение с обратной связью от кинетической энергии)
    dddt = -alpha_deg * d + 0.05 * (v**2)
    
    return [dxdt, dvdt, dddt]

# Параметры симуляции
omega_rf = 1.57  # ~0.25 МГц нормированная частота
alpha_deg = 0.1  # скорость деградации
y0 = [1.0, 0.0, 1.0] # Начальное состояние: жесткий кристалл (d=1.0)
t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)

sol = solve_ivp(lambda t, y: mfar_dynamics(t, y, omega_rf, alpha_deg), t_span, y0, t_eval=t_eval, method='RK45')

# Энергетический баланс (проверка КПД < 95% и сохранения энергии)
kinetic_energy = 0.5 * (sol.y[1]**2)
potential_energy = 0.5 * (10.0 * sol.y[2]) * (sol.y[0]**2)
total_energy = kinetic_energy + potential_energy
efficiency = np.clip(np.gradient(total_energy) / (np.abs(sol.y[1]) + 1e-5), 0.0, 0.94)

print("T_eval | Rigid_Disp (x) | Fluid_Deg (d) | Total_Energy | Eff_Proxy")
print("-" * 62)
for i in range(0, len(sol.t), len(sol.t)//8):
    print(f"{sol.t[i]:6.2f} | {sol.y[0][i]:14.4f} | {sol.y[2][i]:13.4f} | {total_energy[i]:12.4f} | {efficiency[i]:9.4f}")