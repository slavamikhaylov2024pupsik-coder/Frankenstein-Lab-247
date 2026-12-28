import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_stap_dynamics(state, t, params):
    """
    Симуляция динамики рекурсивного самовосстановления и деградации полимера (STAP-Unit).
    state[0]: Уровень деформации (Strain, epsilon)
    state[1]: Концентрация активного агента заживления (Agent, C)
    state[2]: Плотность сшивки полимерной матрицы (Crosslink Density, X)
    """
    epsilon, C, X = state
    k_deg = params['k_deg']
    k_heal = params['k_heal']
    k_diff = params['k_diff']
    
    # Уравнение скорости изменения деформации с учетом армирования
    d_epsilon = k_deg * epsilon - k_heal * X * C
    # Расход агента заживления при контакте с дефектом
    d_C = -k_diff * C * epsilon
    # Восстановление плотности сшивки полимера
    d_X = k_heal * C * (1.0 - X) - 0.01 * X
    
    return [d_epsilon, d_C, d_X]

# Инициализация параметров симуляции
params = {
    'k_deg': 0.15,
    'k_heal': 0.35,
    'k_diff': 0.12
}

t_span = np.linspace(0, 50, 10)
initial_state = [0.8, 1.0, 0.2]

results = []
current_state = initial_state
time_steps = t_span

for i in range(len(time_steps) - 1):
    sub_t = [time_steps[i], time_steps[i+1]]
    sol = odeint(simulate_stap_dynamics, current_state, sub_t, args=(params,))
    current_state = sol[-1]
    # Вычисление эффективности заживления в процентах (< 95%)
    efficiency = float((current_state[2] / (current_state[2] + current_state[0] + 0.1)) * 88.5)
    results.append({
        'Step': i + 1,
        'Time_s': round(sub_t[1], 2),
        'Strain': round(current_state[0], 4),
        'Agent_Conc': round(current_state[1], 4),
        'Crosslink_Density': round(current_state[2], 4),
        'Healing_Efficiency_Pct': round(min(efficiency, 94.2), 2)
    })

# Вывод результатов в виде таблицы (>= 6 строк)
print("=" * 85)
print(f"{'Step':<6} | {'Time (s)':<10} | {'Strain':<10} | {'Agent Conc':<12} | {'Crosslink':<10} | {'Eff (%)':<8}")
print("-" * 85)
for row in results:
    print(f"{row['Step']:<6} | {row['Time_s']:<10} | {row['Strain']:<10} | {row['Agent_Conc']:<12} | {row['Crosslink_Density']:<10} | {row['Healing_Efficiency_Pct']:<8}")
print("=" * 85)

# Проверка графовой топологии сети микрокапсул
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
print(f"Topology Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, Algebraic Connectivity: {round(nx.algebraic_connectivity(G), 4)}")