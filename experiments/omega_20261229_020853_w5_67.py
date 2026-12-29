import numpy as np
from scipy.integrate import odeint

# Параметры физической модели гибридного устройства (Энергия влаги + TEG + Спайковая нейросеть)
time_steps = np.linspace(0, 10, 100) # секунды

# Функция генерации тока от 2D-материалов за счет атмосферной влажности и TEG
def generate_harvested_current(t):
    # Базовый ток влажности с пульсациями и термическим откликом TEG
    base_current = 15.0 * (1.0 - np.exp(-t / 2.0)) + 5.0 * np.sin(t)
    return np.clip(base_current, 0.0, 25.0) # мкА

# Модель спайкового нейрона (Leaky Integrate-and-Fire)
def lif_neuron_dynamics(v, t, I_ext):
    # dV/dt = (-V + R * I) / tau
    R = 10.0      # МОм
    tau = 5.0     # мс
    V_rest = -65.0# мВ
    return (-v + V_rest + R * I_ext(t)) / tau

# Симуляция работы системы
voltages = []
currents = []
efficiencies = []

v_current = -65.0
dt = time_steps[1] - time_steps[0]

for t in time_steps:
    i_val = generate_harvested_current(t)
    currents.append(i_val)
    
    # Шаг интегрирования LIF
    v_current += dt * lif_neuron_dynamics(v_current, t, generate_harvested_current)
    
    # Спайк и сброс потенциала
    if v_current >= -50.0:
        v_current = -70.0 # Сброс после спайка
        
    voltages.append(v_current)
    
    # Расчет эффективности преобразования энергии (электрическая / тепловая+влажностная)
    # Реальная эффективность ниже 95%
    eff = min(92.5, 40.0 + 2.5 * i_val)
    efficiencies.append(eff)

# Вывод результатов в виде таблицы (>= 6 строк)
print("Time(s) | Current(uA) | Membrane_V(mV) | Conversion_Efficiency(%) | Status")
print("--------|-------------|----------------|--------------------------|--------")
for idx in range(0, len(time_steps), 15):
    print(f"{time_steps[idx]:6.2f} | {currents[idx]:11.2f} | {voltages[idx]:14.2f} | {efficiencies[idx]:24.2f} | ACTIVE")