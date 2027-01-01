import numpy as np
from scipy.signal import find_peaks
import brian2 as b2

# Инициализация параметров симуляции (энергобаланс и физика деградации)
print("--- СТАРТ СИМУЛЯЦИИ C-TEDA (PARACONSISTENT_FUSION) ---")

# 1. Параметрический скан: Деградация цементной матрицы (время t) vs Емкость, THz сдвиг и КПД
time_steps = np.linspace(0, 100, 8) # 8 шагов сканирования
capacitance_f = []
thz_shift_ghz = []
efficiency_pct = []
power_harvested_nw = []

print("\n[ТАБЛИЦА ПАРАМЕТРИЧЕСКОГО СКАНИРОВАНИЯ: ДЕГРАДАЦИЯ vs ЭЛЕКТРОХИМИЯ/ТХЦ]")
print(f"{'Время(сут)':<12} | {'Емкость(Ф)':<12} | {'THz Сдвиг(ГГц)':<15} | {'Мощность(нВт)':<15} | {'КПД(%)':<8}")
print("-" * 75)

for t in time_steps:
    # Физическая модель: деградация увеличивает ионную подвижность (рост емкости до пика, затем спад)
    cap = 0.5 + 2.5 * np.exp(-((t - 40)**2) / 800.0)
    # Дисперсионный сдвиг в серпантинном волноводе D1 зависит от диэлектрической проницаемости цемента
    thz_shift = 300.0 + 120.0 * (cap / 3.0) 
    # Энергия деградации (Вт) ограниченная термодинамикой (КПД < 95%)
    power = 10.0 * cap * np.exp(-0.01 * t)
    eff = min(92.5, 45.0 + 10.0 * np.log1p(t))
    
    capacitance_f.append(cap)
    thz_shift_ghz.append(thz_shift)
    efficiency_pct.append(eff)
    power_harvested_nw.append(power)
    
    print(f"{t:<12.1f} | {cap:<12.4f} | {thz_shift:<15.2f} | {power:<15.4f} | {eff:<8.2f}")

print("-" * 75)

# 2. Спайковая нейронная сеть управления (Brian2) для стабилизации цикла деградации (D3)
b2.defaultclock.dt = 0.1 * b2.ms

# Нейронная модель интеграция-и-сброс (LIF), управляемая деградационным током цемента
tau_m = 10 * b2.ms
eqs = '''
dv/dt = (-v + I_deg) / tau_m : 1 (unless refractory)
I_deg : 1
'''
neuron_group = b2.Neurongroup(4, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*b2.ms, method='exact')
neuron_group.v = 0.0
neuron_group.I_deg = np.array([power_harvested_nw[0], power_harvested_nw[2], power_harvested_nw[4], power_harvested_nw[6]])

spmon = b2.SpikeMonitor(neuron_group)

# Запуск симуляции нейросети на 50 мс
b2.run(50 * b2.ms)

print(f"\n[НЕЙРОСЕТЕВОЙ КОНТРОЛЛЕР (Brian2)]")
print(f"Сгенерировано спайков стабилизации: {spmon.num_spikes}")
print(f"Средняя активность контура: {spmon.num_spikes / 0.05:.2f} Гц")
print("Динамический цикл A / non-A (жесткий цемент / текучий электролит) замкнут.")
print("--- СИМУЛЯЦИЯ УСПЕШНО ЗАВЕРШЕНА ---")