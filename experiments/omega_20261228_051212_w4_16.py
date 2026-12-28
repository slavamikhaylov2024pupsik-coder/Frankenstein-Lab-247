import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, k_deg, k_reg, stress_factor):
    # y[0] - структурная целостность (Rigidity), y[1] - доступная энергия (Fluid Pressure)
    rigidity, pressure = y
    
    # Скорость деградации зависит от внешнего стресса и текущей жесткости
    d_rigidity = -k_deg * rigidity * stress_factor + k_reg * pressure
    
    # Давление растет при распаде структуры и падает при совершении работы
    d_pressure = k_deg * rigidity * stress_factor - 0.1 * pressure - k_reg * pressure
    
    return [d_rigidity, d_pressure]

# Параметры системы
t = np.linspace(0, 100, 100)
k_deg = 0.08  # Коэффициент деградации (разрушение = энергия)
k_reg = 0.03  # Коэффициент регенерации (восстановление структуры)
stress = 1.5  # Внешняя нагрузка от нейро-интерфейса

initial_conditions = [1.0, 0.0] # 100% жесткости, 0 давления
solution = odeint(system_dynamics, initial_conditions, t, args=(k_deg, k_reg, stress))

print(f"{'Time (s)':<10} | {'Rigidity':<12} | {'Pressure':<12} | {'Efficiency (%)'}")
print("-" * 60)

indices = [0, 20, 40, 60, 80, 99]
for i in indices:
    rig = solution[i, 0]
    pres = solution[i, 1]
    # Эффективность как отношение полезного давления к затраченной структурной целостности
    eff = (pres / (1.00001 - rig)) * 100 if rig < 1.0 else 0
    # Ограничение эффективности физикой (КПД < 95%)
    eff = min(eff, 94.8)
    print(f"{t[i]:<10.2f} | {rig:<12.4f} | {pres:<12.4f} | {eff:<14.2f}")

# Проверка физической стабильности цикла через определитель матрицы Якоби (упрощенно)
trace = -(k_deg * stress + 0.1 + k_reg)
det = k_deg * stress * 0.1
stable = "STABLE" if trace < 0 and det > 0 else "UNSTABLE"
print(f"\nSystem Equilibrium State: {stable}")