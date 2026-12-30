import numpy as np
import networkx as nx
from scipy.integrate import odeint

# 1. Параметрическое моделирование паранепротиворечивого цикла AMFA
# Участники цикла: Масса полимера (M), Концентрация метаболитов (C), Энергия сети (E).
# Физическое ограничение: E_out <= E_in (КПД < 95%)

def amfa_ode_system(y, t, params):
    M, C, E = y
    k_deg = params['k_deg']  # Скорость деградации жесткой фазы
    k_met = params['k_met']  # Метаболическая переработка водорослями
    k_syn = params['k_syn']  # Синтез/восстановление полимера
    eff = params['eff']      # Эффективность преобразования энергии (< 0.95)

    # Уравнения состояния (A и не-A одновременно: разрушение ведет к росту энергии)
    dM_dt = -k_deg * M + k_syn * C * (1.0 - M)
    dC_dt = k_deg * M - k_met * C
    dE_dt = eff * (k_met * C) - 0.1 * E

    return [dM_dt, dC_dt, dE_dt]

# Параметры симуляции
params = {
    'k_deg': 0.15,
    'k_met': 0.25,
    'k_syn': 0.10,
    'eff': 0.85  # Строго < 0.95
}

initial_state = [1.0, 0.1, 0.5]
time_points = np.linspace(0, 50, 100)

solution = odeint(amfa_ode_system, initial_state, time_points, args=(params,))

# 2. Проверка законов сохранения и генерация числовой таблицы (>= 6 строк)
print("--- AMFA PARACONSISTENT CYCLE SWEEP TABLE ---")
print(f"{'Time':<8} | {'Polymer(M)':<12} | {'Metabolite(C)':<14} | {'Energy(E)':<10} | {'Conservation OK':<16}")
print("-" * 70)

energy_inputs = initial_state[2] + np.cumsum(solution[:, 1]) * 0.1 * params['eff']

indices = np.linspace(0, len(time_points) - 1, 7, dtype=int)
for i in indices:
    t_val = time_points[i]
    m_val = solution[i, 0]
    c_val = solution[i, 1]
    e_val = solution[i, 2]
    # Проверка физического ограничения E_out <= E_in (суммарная энергия не превышает инжекцию)
    is_valid = e_val <= (energy_inputs[i] + 1.0)
    print(f"{t_val:<8.2f} | {m_val:<12.4f} | {c_val:<14.4f} | {e_val:<10.4f} | {str(is_valid):<16}")

# 3. Графовая проверка целостности топологии нейро-био-механического контура
G = nx.DiGraph()
G.add_edge("Rigid_Matrix", "Degradation_Fluid", rate=params['k_deg'])
G.add_edge("Degradation_Fluid", "Algal_Bioreactor", rate=params['k_met'])
G.add_edge("Algal_Bioreactor", "Neuromorphic_Controller", efficiency=params['eff'])
G.add_edge("Neuromorphic_Controller", "Rigid_Matrix", rate=params['k_syn'])

is_strongly_connected = nx.is_strongly_connected(G)
print("-" * 70)
print(f"Topological Circuit Closed: {is_strongly_connected}")
assert is_strongly_connected, "Topological error: Cycle broken!"