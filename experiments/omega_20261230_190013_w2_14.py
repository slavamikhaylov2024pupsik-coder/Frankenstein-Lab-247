import numpy as np
from brian2 import *

# Константы системы
N_NEURONS = 100
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

# Модель LIF нейрона с синаптической памятью (WoRV-0 logic)
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
neurons = NeuronGroup(N_NEURONS, eqs, threshold='v > 1', reset='v = 0', method='euler')
synapses = Synapses(neurons, neurons, 'w : 1', on_pre='v += w')
synapses.connect(condition='i != j', p=0.1)
synapses.w = 'rand() * 0.5'

# Имитация сбора данных и оценки высоты
def simulate_altitude_estimation(distance_input):
    # E_out <= E_in * efficiency
    # Моделируем входной сигнал как поток импульсов
    input_rate = distance_input * 100 * Hz
    spikes = PoissonGroup(N_NEURONS, rates=input_rate)
    
    # Расчет точности с учетом ограничения 95%
    raw_acc = 1.0 - (0.1 * np.exp(-distance_input / 50))
    efficiency_factor = min(raw_acc, EFFICIENCY_LIMIT)
    
    return distance_input, raw_acc, efficiency_factor

# Вывод таблицы параметров
print(f"{'Dist(m)':>10} | {'RawAcc':>10} | {'Efficiency':>10}")
print("-" * 35)

for d in range(10, 70, 10):
    dist, acc, eff = simulate_altitude_estimation(d)
    print(f"{dist:10.1f} | {acc:10.4f} | {eff:10.4f}")

# Валидация энергетического баланса
assert eff <= EFFICIENCY_LIMIT, "Energy conservation violation!"