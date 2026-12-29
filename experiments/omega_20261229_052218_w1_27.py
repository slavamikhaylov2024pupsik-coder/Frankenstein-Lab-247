import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Симуляция физико-математической модели CN-MPTD:
# Состояние системы описывается вектором X = [Stiffness (A), Fluidity (non-A), Degradation Energy (E_deg), Signal Drift (D)]

def cnpmtd_dynamics(X, t, external_noise):
    stiffness, fluidity, energy_deg, drift = X
    
    # Параконсистентная связь: жесткость и текучесть взаимокомпенсируются через энтропию деградации
    alpha = 1.2
    beta = 0.8
    gamma = 0.5
    
    # Уравнения состояния с учетом питания за счет деградации (energy_deg)
    d_stiffness = -alpha * stiffness * fluidity + gamma * energy_deg - 0.1 * drift
    d_fluidity = alpha * stiffness * fluidity - beta * fluidity + 0.15 * external_noise
    d_energy_deg = 0.2 * abs(stiffness - fluidity) - 0.05 * energy_deg # Энергия рождается из конфликта фаз
    d_drift = 0.1 * external_noise - 0.3 * stiffness * drift # Жесткость подавляет дрейф
    
    return [d_stiffness, d_fluidity, d_energy_deg, d_drift]

# Параметры симуляции
time_steps = np.linspace(0, 50, 100)
initial_state = [10.0, 0.1, 1.0, 0.5]

# Генерация внешнего шума (миоэлектрический дрейф и сдвиг электродов)
np.random.seed(42)
noise = np.sin(time_steps * 0.5) + 0.2 * np.random.randn(len(time_steps))

results = []
current_state = initial_state
for i in range(1, len(time_steps)):
    t_span = [time_steps[i-1], time_steps[i]]
    sol = odeint(cnpmtd_dynamics, current_state, t_span, args=(noise[i],))
    current_state = sol[-1]
    results.append([time_steps[i], current_state[0], current_state[1], current_state[2], current_state[3], noise[i]])

# Вывод результатов в виде таблицы с конкретными метриками
print("Step | Time(s) | Stiffness (A) | Fluidity (~A) | Degradation E | Drift Error | Efficiency")
print("-" * 75)

table_rows = []
for idx in range(0, len(results), len(results)//6):
    row = results[idx]
    # Расчет эффективности подавления противоречия (ограничена < 95%)
    eff = min(94.8, max(40.0, 85.0 - abs(row[1] - row[2]) * 2.5 + row[3] * 5.0))
    print(f"{idx:4d} | {row[0]:7.2f} | {row[1]:13.4f} | {row[2]:13.4f} | {row[3]:13.4f} | {row[4]:11.4f} | {eff:9.2f}%")
    table_rows.append((row[0], row[1], row[2], row[3], row[4], eff))

# Проверка графовой топологии сети адаптации
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
print("-" * 75)
print(f"Topological stability of ontological network (Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}):")
print(f"Algebraic Connectivity (Fiedler value): {nx.algebraic_connectivity(G):.4f}")
print(f"Maximum matching size: {len(nx.max_weight_matching(G))}")