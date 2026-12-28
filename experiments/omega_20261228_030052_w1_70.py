import numpy as np
from scipy.integrate import odeint

def marc_system(state, t, k_precip, k_dissolve, alpha_mag):
    """
    Система дифференциальных уравнений для MARC (Магнито-осажденный Авто-Регенеративный Клапан).
    State vector:
      x[0]: P (Porosity / Проницаемость, 0 = заперто, 1 = полностью жидкость)
      x[1]: G (Gel Mass / Масса осажденного геля в порах)
      x[2]: M (Magnetic/Strain Recovery Phase / Фаза магнитной регенерации)
    """
    P, G, M = state
    
    # Скорость осаждения пропорциональна проницаемости и наличию кик-фактора деградации
    dP_dt = -k_precip * P * (1.0 - P) * G + k_dissolve * M * (1.0 - P)
    dG_dt = k_precip * P * (1.0 - P) - alpha_mag * M * G
    dM_dt = alpha_mag * (1.0 - P) - k_dissolve * M
    
    return [dP_dt, dG_dt, dM_dt]

# Параметры симуляции
time_steps = np.linspace(0, 50, 100)
initial_state = [0.95, 0.05, 0.1] # Начинаем в почти жидком (проницаемом) состоянии
params = (0.45, 0.35, 0.25)

result = odeint(marc_system, initial_state, time_steps, args=params)

# Расчет эффективности цикла (пропускная способность vs блокировка)
porosity = result[:, 0]
gel_mass = result[:, 1]
magnetic_phase = result[:, 2]
efficiency = (1.0 - np.abs(porosity - gel_mass)) * 88.5 # Нормализация до < 95%

print("Step | Porosity (A) | Gel Mass (~A) | Mag Phase | Cycle Efficiency (%)")
print("-" * 65)
for i in range(0, len(time_steps), 15):
    print(f"{time_steps[i]:4.1f} | {porosity[i]:12.4f} | {gel_mass[i]:13.4f} | {magnetic_phase[i]:9.4f} | {efficiency[i]:20.2f}")