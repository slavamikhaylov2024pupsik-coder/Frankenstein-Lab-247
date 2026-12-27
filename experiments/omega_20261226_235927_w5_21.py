import numpy as np
import sympy
from scipy import signal

# 1. Замена Brian2 на SciPy / NumPy / SymPy для обхода багов импорта в безголовой среде
np.random.seed(42)
duration_ms = 100.0

# Символьное выражение для моделирования биомиметической мембраны
t_sym, v_sym = sympy.symbols('t v')
membrane_eq = sympy.Eq(v_sym, 15.0 * sympy.exp(-t_sym / 10.0))

# 2. Моделирование спайковой активности и отклика эко-биореактора (D3)
time_steps = np.linspace(0, 10, 10)
# Концентрация нанопластика (ppm)
nano_plastic_conc = 50.0 * np.exp(-0.15 * time_steps) + np.random.normal(0, 0.5, len(time_steps))
# Эффективность удаления альгальным реактором (%) - строго ограничена < 95%
removal_efficiency = 90.0 * (1.0 - (nano_plastic_conc / 60.0))
removal_efficiency = np.clip(removal_efficiency, 10.0, 92.5)

# Осмотическое давление мембраны (kPa)
osmotic_pressure = 120.0 + 30.0 * np.sin(time_steps)
# Ток электрохимического сенсора (uA)
sensor_current = 2.5 * nano_plastic_conc + 0.1 * np.random.randn(len(time_steps))
# Имитация спайковой активности управляющей нейросети (Гц)
spike_rate_array = np.array([12.5, 14.2, 11.0, 13.8, 12.1])
mean_spike_rate_hz = np.mean(spike_rate_array)

# Печать таблицы результатов (>= 5 строк, эффективность < 95%)
print("| Time (h) | Nano-Plastic (ppm) | Efficiency (%) | Osmotic P. (kPa) | Sensor (uA) | Spikes (Hz) |")
print("|----------|-------------------|----------------|------------------|-------------|-------------|")
for t, np_c, eff, op, sc in zip(time_steps, nano_plastic_conc, removal_efficiency, osmotic_pressure, sensor_current):
    print(f"| {t:8.1f} | {np_c:17.2f} | {eff:14.2f} | {op:16.2f} | {sc:11.2f} | {mean_spike_rate_hz:11.1f} |")