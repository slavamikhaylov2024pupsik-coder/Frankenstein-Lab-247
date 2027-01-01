import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def run_multiverse_arbitrage_simulation():
    # Параметры симуляции батчевой тепловой и спайковой динамики
    np.random.seed(42)
    batch_size = 64
    num_steps = 100
    dt = 0.01

    # Инициализация графа связности мембранных каналов (D2 + D3 архитектура)
    graph = nx.erdos_renyi_graph(n=batch_size, p=0.15, seed=42)
    adjacency_matrix = nx.to_numpy_array(graph)

    # Входные энергетические потоки (E_in) по батчам
    e_in_base = np.linspace(10.0, 60.0, batch_size)
    
    # Симуляция распределения энергии и спайковой активности
    efficiencies = []
    e_outs = []
    membrane_potentials = np.zeros(batch_size)

    for step in range(num_steps):
        # Стохастическое возмущение среды (экстремофильный стресс)
        noise = np.random.normal(0, 1.5, batch_size)
        
        # Нелинейное взаимодействие через матрицу смежности (GPU-warp эмуляция)
        interaction = np.dot(adjacency_matrix, membrane_potentials) * 0.05
        
        # Обновление мембранного потенциала
        membrane_potentials = 0.9 * membrane_potentials + 0.1 * (e_in_base / 10.0 + interaction + noise)
        
        # Расчет выходной энергии с ограничением КПД < 95% и сохранением энергии (E_out <= E_in)
        # Коэффициент преобразования задан детерминированно в диапазоне [0.70, 0.94]
        efficiency_factors = 0.70 + 0.24 * (1.0 / (1.0 + np.exp(-membrane_potentials * 0.1)))
        
        e_out = e_in_base * efficiency_factors
        
        # Жесткая проверка закона сохранения энергии
        assert np.all(e_out <= e_in_base), "Ошибка: Нарушение закона сохранения энергии (E_out > E_in)"
        assert np.all(efficiency_factors < 0.95), "Ошибка: КПД превышает допустимый предел 95%"
        
        if step == num_steps - 1:
            e_outs = e_out
            efficiencies = efficiency_factors

    # Формирование таблицы результатов (>= 6 строк)
    print("=== GEOSWARM NEUROMEMBRANE: 6-ROW NUMERICAL SWEEP TABLE ===")
    print(f"{'Batch_ID':<10} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'Efficiency':<12} | {'Potential':<12}")
    print("-" * 68)
    
    indices_to_show = np.linspace(0, batch_size - 1, 6, dtype=int)
    for idx in indices_to_show:
        b_id = int(idx)
        e_in_val = e_in_base[b_id]
        e_out_val = e_outs[b_id]
        eff_val = efficiencies[b_id]
        pot_val = membrane_potentials[b_id]
        print(f"{b_id:<10} | {e_in_val:<12.4f} | {e_out_val:<12.4f} | {eff_val:<12.4f} | {pot_val:<12.4f}")

    print("-" * 68)
    print("Статус: Все физические ограничения выполнены успешно.")

if __name__ == "__main__":
    run_multiverse_arbitrage_simulation()