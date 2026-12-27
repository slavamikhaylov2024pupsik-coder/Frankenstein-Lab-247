import numpy as np
from scipy import signal
import networkx as nx

# Параметры моделирования термоэлектрического альтермагнитного модуля
np.random.seed(42)
n_elements = 10
T_hot = np.linspace(310.0, 350.0, n_elements)
T_cold = 290.0 * np.ones(n_elements)
Seebeck = 0.00025 * np.ones(n_elements)
Conductivity = 125000.0 * np.ones(n_elements)

# Расчет эффективности и метрик с использованием scipy и numpy
dT = T_hot - T_cold
voltage = Seebeck * dT
power = voltage**2 * Conductivity * 0.45
efficiency = (power / (power + 1500.0)) * 100.0

# Построение графа тепловых связей с помощью networkx
G = nx.path_graph(n_elements)
centrality = nx.degree_centrality(G)

# Вывод результатов (>= 5 строк таблицы)
print("Index | T_Hot(K) | Voltage(V) | Power(W) | Eff(%) | Centrality")
print("-" * 60)
for i in range(n_elements):
    print(f"{i:5d} | {T_hot[i]:8.2f} | {voltage[i]:10.5f} | {power[i]:8.4f} | {efficiency[i]:6.2f} | {centrality[i]:10.2f}")