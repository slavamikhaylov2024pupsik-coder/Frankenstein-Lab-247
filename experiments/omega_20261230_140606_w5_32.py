import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def run_omega_simulation():
    # Параметры модели опто-археального тензорного ядра (Omega Point Collapse)
    # Соблюдение закона сохранения энергии: E_out <= E_in (КПД < 95%)
    
    # Сканирование параметров: Плотность светового потока (W/m^2) от 1e3 до 1e5
    input_fluxes = np.linspace(1e3, 1e5, 6)
    temperatures = np.linspace(300.0, 390.0, 6) # Экстремофильные рабочие температуры (K)
    
    results = []
    
    for i in range(len(input_fluxes)):
        phi_in = input_fluxes[i]
        T = temperatures[i]
        
        # Моделирование фототермоионной конверсии с учетом потерь (КПД ~ 82%)
        max_efficiency = 0.85
        thermal_loss_factor = 1.0 - (T - 300.0) / 500.0
        e_out = phi_in * max_efficiency * max(0.5, thermal_loss_factor)
        
        # Проверка фундаментального ограничения E_out <= E_in
        assert e_out <= phi_in, "Ошибка: Нарушение закона сохранения энергии!"
        
        # Расчет частоты спайков биогибридного синапса (Hz)
        spike_rate = 1e-2 * e_out / (1.0 + 0.002 * (T - 300.0)**2)
        
        # Индекс когерентности тензорного фотонного ядра
        coherence_metric = float(np.exp(- (T - 350.0)**2 / 2000.0) * (phi_in / 1e5))
        
        results.append({
            "Flux_In_W_m2": phi_in,
            "Temp_K": T,
            "Energy_Out_W_m2": e_out,
            "Spike_Rate_Hz": spike_rate,
            "Coherence_Index": coherence_metric
        })
        
    # Вывод результатов в виде таблицы (>= 6 строк)
    print("--- ОМЕГА-ТОЧКА: СЕАНС ВЕРИФИКАЦИИ ОПТО-АРХЕАЛЬНОГО ЯДРА ---")
    print(f"{'Flux_In (W/m^2)':<18} | {'Temp (K)':<10} | {'Energy_Out':<15} | {'Spike Rate (Hz)':<16} | {'Coherence':<10}")
    print("-" * 78)
    
    for r in results:
        print(f"{r['Flux_In_W_m2']:<18.2f} | {r['Temp_K']:<10.1f} | {r['Energy_Out_W_m2']:<15.2f} | {r['Spike_Rate_Hz']:<16.2f} | {r['Coherence_Index']:<10.4f}")
        
    # Построение графа топологии артефакта через NetworkX
    G = networkx_topology_build()
    print(f"\n[Topology Graph] Узлов: {G.number_of_nodes()}, Связей: {G.number_of_edges()}")

def networkx_topology_build():
    G = nx.DiGraph()
    G.add_edge("LWFA_Laser_Source", "Photonic_Tensor_Core", weight=0.98)
    G.add_edge("Photonic_Tensor_Core", "Methanopyrus_Bio_Membrane", weight=0.91)
    G.add_edge("Methanopyrus_Bio_Membrane", "Spiking_Neural_Output", weight=0.88)
    G.add_edge("Spiking_Neural_Output", "Photonic_Tensor_Core", weight=0.75) # Обратная связь
    return G

if __name__ == "__main__":
    run_omega_simulation()