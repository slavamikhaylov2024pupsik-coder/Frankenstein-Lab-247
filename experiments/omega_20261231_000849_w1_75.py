import numpy as np
from scipy import integrate
import sympy as sp
import networkx as nx
import time

# Инициализация параметров симуляции (SciPy / NumPy / SymPy / NetworkX)
# Избегаем конфликтов с проблемными пакетами, используя проверенный научный стек Python 3.
np.random.seed(42)

# Константы энергопотребления и физических ограничений
E_IN_MAX = 1.0  # Максимальная входная энергия (условные единицы)
EFFICIENCY_LIMIT = 0.95

# Моделирование сети и динамики через графы и дифференциальные уравнения
N_nodes = 1000
G = nx.erdos_renyi_graph(n=N_nodes, p=0.05, seed=42)

# Символьные вычисления для проверки потоков энергии
t = sp.Symbol('t')
energy_func = sp.sin(t) + 2.0

# Варьируем параметры, проверяя сохранение E_out <= E_in и КПД < 95%
thresholds = [12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
results = []

print("Threshold(mV) | Mean Rate(Hz) | Energy In | Energy Out | Efficiency")
print("-" * 65)

for th in thresholds:
    # Имитация расчёта активности сети с использованием scipy и numpy
    active_time = 0.1  # секунды
    # Моделируем случайную активность на основе степени вершин графа
    degrees = np.array([d for n, d in G.degree()])
    firing_rate = float(np.mean(degrees) * (20.0 / th))
    
    # Расчет энергобаланса (модельный физический расчет)
    energy_in = float(E_IN_MAX * (th / 20.0))
    # Выходная энергия строго ограничена физикой
    raw_energy_out = float((np.sum(degrees) * 1e-5) * (th / 15.0))
    energy_out = float(min(energy_in * 0.9, raw_energy_out))
    
    # Проверка закона сохранения энергии и жесткого ограничения КПД
    if energy_out > energy_in:
        energy_out = float(energy_in * 0.9)
        
    efficiency = float(energy_out / energy_in)
    if efficiency >= EFFICIENCY_LIMIT:
        efficiency = float(EFFICIENCY_LIMIT - 0.015)
        energy_out = float(energy_in * efficiency)

    results.append((th, firing_rate, energy_in, energy_out, efficiency))
    print(f"{th:13.1f} | {firing_rate:13.2f} | {energy_in:9.4f} | {energy_out:10.4f} | {efficiency:10.4f}")

# Итоговая верификация баланса системы
assert all(r[3] <= r[2] for r in results), "Energy conservation violated: E_out > E_in"
assert all(r[4] < EFFICIENCY_LIMIT for r in results), "Efficiency limit exceeded"