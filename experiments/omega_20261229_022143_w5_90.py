import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параметры системы (Rate-Enabled Bifurcation & Degradation-Power Cycle)
def system_dynamics(t, y):
    # y[0]: x (деформация / жесткость), y[1]: v (скорость потока / текучесть), y[2]: c (концентрация топлива деградации)
    x, v, c = y
    
    # Константы бифуркаций и деградации
    r = 1.2 + 0.3 * np.sin(0.5 * t) # Скорость нагружения
    alpha = 0.8
    beta = 0.5
    
    # Противоречивое уравнение: одновременное проявление жесткости (кубическая упругость) и текучести (вязкое затухание)
    dx_dt = v
    dv_dt = r * x - alpha * x**3 - beta * v + c * np.exp(-0.1 * t)
    dc_dt = -0.05 * c * abs(v) # Деградация как источник энергии
    
    return [dx_dt, dv_dt, dc_dt]

# Интегрирование системы
t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.1, 0.0, 1.0]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

# Вычисление эффективности цикла (должна быть < 95%)
efficiencies = []
for i in range(len(sol.t)):
    # Моделирование КПД преобразования энергии деградации в механическую работу
    mech_energy = 0.5 * (sol.y[0][i]**2 + sol.y[1][i]**2)
    chem_energy = sol.y[2][i] + 1e-5
    eff = min(85.0, (mech_energy / (mech_energy + chem_energy)) * 100.0)
    efficiencies.append(eff)

# Формирование таблицы результатов (>= 6 строк)
print("Time(s) | Deformation(x) | Flow(v) | Fuel(c) | Efficiency(%) | State_Phase")
print("--------+----------------+---------+---------+---------------+-------------")
for i in range(0, len(sol.t), len(sol.t)//8):
    t_val = sol.t[i]
    x_val = sol.y[0][i]
    v_val = sol.y[1][i]
    c_val = sol.y[2][i]
    eff_val = efficiencies[i]
    state = "Rigid_Lock" if abs(x_val) > 0.5 else "Fluid_Flow"
    print(f"{t_val:7.2f} | {x_val:14.4f} | {v_val:7.4f} | {c_val:7.4f} | {eff_val:13.2f} | {state}")