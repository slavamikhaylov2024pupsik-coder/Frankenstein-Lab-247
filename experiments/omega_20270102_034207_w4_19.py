import numpy as np
import networkx as nx
from scipy.integrate import odeint

def run_paraconsistent_simulation():
    # Параметры моделирования цикла деградация-питание
    time_steps = 1000
    dt = 0.01
    time_axis = np.linspace(0, time_steps * dt, time_steps)
    
    # Инициализация графа метаболических и механических связей (NetworkX)
    G = nx.erdos_renyi_graph(n=12, p=0.4, seed=42)
    for (u, v) in G.edges():
        G.edges[u, v]['degradation_rate'] = np.random.uniform(0.01, 0.05)
        G.edges[u, v]['stress_tolerance'] = np.random.uniform(0.5, 2.0)

    # Параконсистентные переменные состояния: A (жесткость/порядок) и non-A (текучесть/деградация)
    A_rigidity = np.zeros(time_steps)
    non_A_fluidity = np.zeros(time_steps)
    energy_harvested = np.zeros(time_steps)
    
    # Начальные условия
    A_rigidity[0] = 1.0
    non_A_fluidity[0] = 0.1
    
    # Кинетический цикл (разрешение противоречия через стационарные колебания)
    efficiency_cap = 0.92  # Ограничение КПД < 95%
    
    for t in range(1, time_steps):
        # Скорость распада пропорциональна жесткости и текущему уровню энтропии
        deg_flux = A_rigidity[t-1] * 0.08 * (1.0 + 0.2 * np.sin(t * dt * 2.0))
        # Синтез (регенерация) пропорционален высвобожденной энергии распада
        synth_flux = non_A_fluidity[t-1] * 0.06 * efficiency_cap
        
        # Обновление состояния A (жесткость) и non-A (деградация/текучесть)
        dA = synth_flux - deg_flux
        dF = deg_flux - synth_flux
        
        A_rigidity[t] = np.clip(A_rigidity[t-1] + dA * dt, 0.05, 2.0)
        non_A_fluidity[t] = np.clip(non_A_fluidity[t-1] + dF * dt, 0.05, 2.0)
        
        # Захваченная энергия от деградационного потока (E_out <= E_in)
        raw_energy = deg_flux * 1.5
        energy_harvested[t] = min(raw_energy, raw_energy * efficiency_cap)

    # Формирование таблицы численного скан-тестирования (>= 6 строк)
    print("=== ПАРАКОНСИСТЕНТНЫЙ СВЕП-АНАЛИЗ ЦИКЛА (DEGRADATION-DRIVEN SYSTEM) ===")
    print(f"{'Шаг':<6} | {'Время (с)':<10} | {'Жёсткость [A]':<15} | {'Текучесть [non-A]':<18} | {'Энергия (Дж)':<15}")
    print("-" * 75)
    
    sample_indices = np.linspace(0, time_steps - 1, 8, dtype=int)
    results_table = []
    
    for idx in sample_indices:
        t_val = time_axis[idx]
        a_val = A_rigidity[idx]
        f_val = non_A_fluidity[idx]
        e_val = energy_harvested[idx]
        
        row_str = f"{idx:<6} | {t_val:<10.2f} | {a_val:<15.4f} | {f_val:<18.4f} | {e_val:<15.4f}"
        print(row_str)
        results_table.append((idx, t_val, a_val, f_val, e_val))
        
    return results_table

if __name__ == "__main__":
    run_paraconsistent_simulation()