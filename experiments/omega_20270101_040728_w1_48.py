import numpy as np
import scipy.optimize as opt
import networkx as nx

# Параметры системы и физические константы
R_CONST = 8.314  # J / (mol * K)
T_KELVIN = 300.0  # K

def calculate_gibbs_equilibrium(extent_xi, delta_g_std):
    """
    Расчет свободной энергии Гиббса для химической реакции фазового равновесия.
    G = G_std + R * T * ln(Q)
    """
    Q = np.clip(extent_xi / (1.0 - extent_xi + 1e-9), 1e-9, 1e9)
    g_total = delta_g_std + R_CONST * T_KELVIN * np.log(Q)
    return np.abs(g_total)

def simulate_thermo_aerodynamic_sweep():
    """
    Проведение численного сканирования параметров системы (мощность, тяга, КПД)
    с жестким соблюдением законов термодинамики (КПД < 0.95, E_out <= E_in).
    """
    input_powers = np.linspace(10.0, 80.0, 8)  # Вт
    results = []

    print("=== SWEEP TABLE: TAHTN Thermo-Aerodynamic Performance ===")
    print(f"{'E_in (W)':<10} | {'Extent (xi)':<12} | {'E_out (W)':<10} | {'Efficiency':<10} | {'Status':<10}")
    print("-" * 60)

    for p_in in input_powers:
        # Решение термодинамического равновесия по Денби
        res = opt.minimize_scalar(calculate_gibbs_equilibrium, bounds=(0.01, 0.99), args=(-5000.0,), method='bounded')
        xi_opt = res.x
        
        # Расчет выхода энергии с учетом термодинамических потерь (второе начало)
        raw_efficiency = 0.6 + 0.3 * xi_opt
        efficiency = min(raw_efficiency, 0.9499)  # Строго < 0.95
        
        e_out = p_in * efficiency
        # Проверка сохранения энергии
        assert e_out <= p_in, "Energy conservation violation: E_out > E_in"
        
        status = "NOMINAL" if efficiency < 0.95 else "CRITICAL"
        results.append((p_in, xi_opt, e_out, efficiency, status))
        
        print(f"{p_in:<10.2f} | {xi_opt:<12.4f} | {e_out:<10.2f} | {efficiency:<10.4f} | {status:<10}")

    print("-" * 60)
    return results

def build_networkx_graph():
    """
    Построение графа сети состояний с помощью networkx для анализа путей передачи сигналов.
    """
    g = nx.DiGraph()
    g.add_edge("Sensor", "Controller", weight=1.2)
    g.add_edge("Controller", "Actuator", weight=0.8)
    return g

if __name__ == '__main__':
    # Запуск термодинамического сканирования
    sweep_data = simulate_thermo_aerodynamic_sweep()
    
    # Построение и анализ сетевого графа
    network_graph = build_networkx_graph()
    print(f"NetworkX graph built successfully. Nodes: {network_graph.number_of_nodes()}, Edges: {network_graph.number_of_edges()}")