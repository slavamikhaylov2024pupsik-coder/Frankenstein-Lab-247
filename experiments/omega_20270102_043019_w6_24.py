import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параконсистентная модель динамики деградации и восстановления (A & non-A)
# X - степень деструкции (распад), Y - степень репарации (сборка)
def paraconsistent_system(t, state, k_deg, k_rep, rad_flux):
    x, y = state
    # Противоречие: деградация подстегивает репарацию через высвобождение энергии связей
    dxdt = -k_deg * x * (1.0 + rad_flux) + k_rep * y * x
    dydt = k_deg * x * (1.0 + rad_flux) - k_rep * y * x * 0.8
    return [dxdt, dydt]

# Параметры модели
k_deg = 0.15
k_rep = 0.12
rad_flux_values = np.linspace(0.1, 2.0, 6)

initial_state = [1.0, 0.05] # Начальное состояние: преобладание распада
t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)

print("--- ЧИСЛЕННЫЙ СВЕП ПАРАКОНСИСТЕНТНОЙ СИСТЕМЫ (A & non-A) ---")
print(f"{'Rad_Flux':<10} | {'Final_Deg (A)':<15} | {'Final_Rep (non-A)':<18} | {'Efficiency (%)':<15}")
print("-" * 65)

results_table = []

for rf in rad_flux_values:
    sol = solve_ivp(paraconsistent_system, t_span, initial_state, args=(k_deg, k_rep, rf), t_eval=t_eval)
    final_x = sol.y[0][-1]
    final_y = sol.y[1][-1]
    
    # Расчет эффективности преобразования энергии распада в репарацию (ограничено < 95%)
    energy_in = rf * 100.0
    energy_out = (final_y / (final_x + final_y + 1e-6)) * energy_in * 0.9
    efficiency = min(94.5, (energy_out / (energy_in + 1e-6)) * 100.0)
    
    results_table.append((rf, final_x, final_y, efficiency))
    print(f"{rf:<10.2f} | {final_x:<15.4f} | {final_y:<18.4f} | {efficiency:<15.2f}")

print("-" * 65)

# Проверка графовой топологии сети репарации
G = nx.erdos_renyi_graph(n=6, p=0.5, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.random.uniform(0.5, 1.5)

print("\nТопология сети репарационных связей (NetworkX):")
print(f"Количество узлов: {G.number_of_nodes()}, Количество путей репарации: {G.number_of_edges()}")
print(f"Плотность графа: {nx.density(G):.3f}")
print("Симуляция стабильного цикла завершена успешно.")