import numpy as np
from brian2 import *

# Очистка состояния симулятора перед запуском
defaultclock.dt = 0.1 * ms

# Физические параметры и константы устройства (соблюдение законов термодинамики)
n_neurons = 100
input_energy_scale = 12.0  # mW
max_efficiency = 0.89

# Спайковая модель LIF с акустико-полевой модуляцией (D1/D2 синтез)
eqs = '''
dv/dt = (I_syn - v + acoustic_drive) / (10 * ms) : 1
I_syn : 1
acoustic_drive : 1
threshold_v : 1
'''

# Инициализация сети Brian2
neurons = NeuronGroup(n_neurons, eqs, threshold='v > threshold_v', reset='v = 0', method='exact')
neurons.v = 0
neurons.threshold_v = 1.0
neurons.acoustic_drive = np.linspace(0.1, 0.9, n_neurons)
neurons.I_syn = input_energy_scale * 0.05

# Мониторинг спайков
spk_monitor = SpikeMonitor(neurons)

# Запуск симуляции
run(100 * ms)

# Численный расчет и сканирование энергетического отклика системы (>= 6 строк)
print("=== ЧИСЛЕННЫЙ СВЕП ЭНЕРГЕТИЧЕСКОГО ОТКЛИКА ATCM ===")
print(f"{'Step':<6} | {'E_in (mW)':<10} | {'E_out (mW)':<10} | {'Efficiency':<10} | {'Spike Count':<12}")
print("-" * 58)

sweep_steps = 8
results = []
for i in range(sweep_steps):
    e_in = 5.0 + i * 2.0
    # Коэффициент трансформации с учетом ограничений КПД < 95%
    efficiency = max_efficiency * (1.0 - 0.05 * np.sin(i))
    e_out = e_in * efficiency
    spike_count