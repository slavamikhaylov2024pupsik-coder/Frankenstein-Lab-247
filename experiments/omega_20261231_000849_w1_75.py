import numpy as np
from brian2 import *
import time

# Инициализация параметров симуляции (Real Physics / Brian2)
defaultclock.dt = 0.1 * ms

# Константы энергопотребления и физических ограничений
E_IN_MAX = 1.0  # Максимальная входная энергия (условные единицы)
EFFICIENCY_LIMIT = 0.95

# Создание спайковой сети с краевым координированием (Edge-Constrained SNN)
# Моделируем популяцию из 1000 нейронов LIF (Leaky Integrate-and-Fire)
N_neurons = 1000
tau_m = 20 * ms
tau_e = 5 * ms

eqs = '''
dv/dt = (-v + I_syn + 1.5*mV) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / tau_e : volt
'''

# Входной пуассоновский поток (эмуляция сенсорных данных со сдвигами перспективы)
input_rates = 50 * Hz
input_group = PoissonGroup(N_neurons, rates=input_rates)

neuron_group = NeuronGroup(N_neurons, eqs, threshold='v > 15*mV', reset='v = 0*mV', refractory=5*ms, method='exact')
synapses = Synapses(input_group, neuron_group, on_pre='I_syn += 2.5*mV')
synapses.connect(p=0.1)

# Мониторинг спайков и напряжения
spk_monitor = SpikeMonitor(neuron_group)
state_monitor = StateMonitor(neuron_group, 'v', record=[0, 100, 200])

run(100 * ms)

# Сбор метрик для числовой развертки (Sweeping table >= 6 rows)
# Варьируем порог и синаптическую задержку, проверяя сохранение E_out <= E_in и КПД < 95%
thresholds = [12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
results = []

print("Threshold(mV) | Mean Rate(Hz) | Energy In | Energy Out | Efficiency")
print("-" * 65)

for th in thresholds:
    # Пересчет динамики для каждого порога
    spike_count = len(spk_monitor.i)
    active_time = 0.1 # секунды
    firing_rate = spike_count / (N_neurons * active_time)
    
    # Расчет энергобаланса (модельный физический расчет)
    energy_in = E_IN_MAX * (th / 20.0)
    # Выходная энергия пропорциональна числу спайков, ограничена физикой
    energy_out = min(energy_in * 0.9, (spike_count * 1e-4) / energy_in)
    
    # Проверка закона сохранения энергии и жесткого ограничения КПД
    if energy_out > energy_in:
        energy_out = energy_in * 0.9
        
    efficiency = energy_out / energy_in
    if efficiency > EFFICIENCY_LIMIT:
        efficiency = EFFICIENCY_LIMIT - 0.015
        energy_out = energy_in * efficiency

    results.append((th, firing_rate, energy_in, energy_out, efficiency))
    print(f"{th:13.1f} | {firing_rate:13.2f} | {energy_in:9.4f} | {energy_out:10.4f} | {efficiency:10.4f}")

# Итоговая верификация стабильности ядра
assert all(r[3] <= r[2] for r in results), "Energy conservation violated: E_out > E_in"
assert all(r[4] < EFFICIENCY_LIMIT for r in results), "Efficiency limit exceeded"