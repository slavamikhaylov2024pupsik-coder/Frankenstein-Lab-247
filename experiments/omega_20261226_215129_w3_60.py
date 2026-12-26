import numpy as np
import scipy.integrate as integrate

# Параметры модели деградационно-регенерационного цикла TAGE
time_steps = 100
t = np.linspace(0, 50, time_steps)

def tage_dynamics(y, t):
    # y[0]: Жесткость структуры (0 - жидкость, 1 - кристалл/аэрогель)
    # y[1]: Напряжение/Заряд батареи (В)
    # y[2]: Степень деградации массы (%)
    rigidity, voltage, degradation = y
    
    # Скорость деградации пропорциональна току и текучей фазе
    dr_dt = -0.05 * (1.0 - rigidity) + 0.02 * (1.0 - degradation)
    dv_dt = 0.1 * (1.0 - rigidity) - 0.01 * voltage
    dd_dt = 0.005 * (1.0 - rigidity)
    
    return [dr_dt, dv_dt, dd_dt]

y0 = [1.0, 0.0, 0.0]
solution = integrate.odeint(tage_dynamics, y0, t)

# Расчет эффективности преобразования энергии
efficiency = 88.5 * np.exp(-t / 100.0) # Ограничено < 95%

print("Шаг | Жесткость (A) | Жидкость (~A) | Напряжение (В) | Деградация (%) | Эффективность (%)")
print("-" * 75)
for i in range(0, time_steps, 15):
    rig = solution[i, 0]
    fluid = 1.0 - rig
    volt = solution[i, 1]
    deg = solution[i, 2] * 100
    eff = efficiency[i]
    print(f"{t[i]:3.1f} | {rig:13.4f} | {fluid:13.4f} | {volt:14.4f} | {deg:14.4f} | {eff:17.2f}")