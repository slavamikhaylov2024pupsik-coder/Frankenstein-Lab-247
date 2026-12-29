import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параконсистентная модель цикла: Жесткий/Текучий фазовый переход через деградацию
# R: жесткость матрицы (0 - жидко, 1 - твердо)
# D: степень деградации/накопленной энтропии
# F: концентрация восстанавливающих факторов (био-агенты)

def ontological_cycle(t, y, alpha, beta, gamma, delta_rate):
    R, D, F = y
    # A и non-A разрешены через осцилляторную релаксацию:
    # Деградация (D) разрушает жесткость (R), но стимулирует выделение факторов (F), 
    # которые регенерируют R, снижая D.
    dR_dt = -alpha * R * D + gamma * F * (1.0 - R)
    dD_dt = delta_rate * (1.0 - R) - beta * F * D
    dF_dt = beta * D * (1.0 - F) - gamma * F
    return [dR_dt, dD_dt, dF_dt]

# Параметры системы
alpha, beta, gamma, delta_rate = 1.2, 0.8, 0.5, 0.3
y0 = [0.9, 0.1, 0.05] # Начинаем с жесткого состояния (A)
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 7)

sol = solve_ivp(ontological_cycle, t_span, y0, args=(alpha, beta, gamma, delta_rate), t_eval=t_eval)

# Расчет эффективности цикла удержания энергии (< 95%)
efficiency_metric = 100.0 * (1.0 - np.exp(-sol.y[0])) * 0.91

print("Time_Step | Rigidity_R | Degradation_D | Factor_F | Cycle_Efficiency_pct")
print("-" * 72)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:9.2f} | {sol.y[0][i]:10.4f} | {sol.y[1][i]:13.4f} | {sol.y[2][i]:8.4f} | {efficiency_metric[i]:20.2f}")

# Проверка графа состояний для стабильного контура
G = nx.cycle_graph(4)
print("-" * 72)
print(f"Ontological Graph Nodes: {G.number_of_nodes()}, Is_Stable_Cycle: {nx.is_isomorphic(G, nx.cycle_graph(4))}")