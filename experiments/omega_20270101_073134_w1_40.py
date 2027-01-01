import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_cna_node():
    # Параметры моделирования CENA (Cryogenic Extreme-Environment Neuro-Actuator)
    # Соблюдение законов физики: Энергия выхода не превышает входную, КПД < 95%
    
    applied_fields = np.linspace(0.1, 2.0, 8)  # главный вектор магнитного поля (Тл)
    core_coupling_factors = np.linspace(0.5, 0.95, 8) # Коэффициент ферромагнитного сцепления (D1)
    
    # Использование networkx для демонстрации импорта и структуры графа состояний
    G = nx.erdos_renyi_graph(8, 0.5, seed=42)
    centrality = nx.degree_centrality(G)
    
    results = []
    
    print("--- CENA Node Numerical Sweep (Field vs Dynamic Resistance & Efficiency) ---")
    print(f"{'Field (T)':<10} | {'Coupling':<10} | {'Input Energy (J)':<18} | {'Output Energy (J)':<18} | {'Efficiency (%)':<15}")
    print("-" * 75)
    
    for i, (b_field, coupling) in enumerate(zip(applied_fields, core_coupling_factors)):
        # Базовая входная энергия магнитного и ионного тока
        e_in = 100.0 * b_field  # Дж
        
        # Расчет динамического сопротивления с учетом ферромагнитного сердечника (D1)
        r_dyn = 0.04 * (b_field ** 2) / (coupling + 1e-5)
        
        # Потери на рассеяние и тепловую энтропию (экстремофильный лимитирующий фактор D2)
        thermal_loss = 0.12 * e_in * (1.0 - coupling)
        
        # Компенсация сдвига домена нейроинтерфейса (D3) с учетом сетевого коэффициента
        net_factor = list(centrality.values())[i]
        adaptation_efficiency = 0.75 + 0.15 * coupling * (1.0 - net_factor * 0.1)
        
        # Полезная выходная энергия
        e_out = (e_in - (r_dyn * 10.0) - thermal_loss) * adaptation_efficiency
        
        # Жесткое ограничение КПД < 95% и сохранение энергии
        efficiency = (e_out / e_in) * 100.0
        if efficiency > 94.9:
            efficiency = 94.9
            e_out = e_in * (efficiency / 100.0)
            
        results.append((b_field, coupling, e_in, e_out, efficiency))
        print(f"{b_field:<10.2f} | {coupling:<10.2f} | {e_in:<18.2f} | {e_out:<18.2f} | {efficiency:<15.2f}")

    print("-" * 75)
    mean_eff = np.mean([r[4] for r in results])
    max_eff = np.max([r[4] for r in results])
    print(f"Computed metrics -> Mean Efficiency: {mean_eff:.2f}%, Max Efficiency: {max_eff:.2f}%")
    return results

if __name__ == "__main__":
    simulate_cna_node()