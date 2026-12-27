import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_oe_gcn_node():
    # Параметры моделирования туннельно-лимитированного PbS/rGO микрохемирезистора
    time_steps = np.linspace(0, 3600, 100) # 1 час мониторинга в секундах
    # Кинетика сорбции NO2 (модель псевдо-первого порядка)
    k_sorption = 0.0025 # с^-1
    c_gas = 1.5 # ppm
    
    # Сопротивление базовое
    r_base = 100.0 # кОм
    
    # Расчет изменения сопротивления во времени из-за туннельного эффекта
    delta_r = r_base * (1.0 - np.exp(-k_sorption * time_steps * c_gas))
    conductivity = 1.0 / (r_base + delta_r)
    
    # Эффективность передачи данных и квантовая точность синхронизации
    # КПД передачи энергии/сигнала по кабелю
    efficiency_base = 92.4
    noise_factor = np.random.normal(0, 0.5, len(time_steps))
    signal_fidelity = efficiency_base - (delta_r / r_base) * 2.0 + noise_factor
    
    # Сборка таблицы метрик (>= 6 строк)
    results = []
    indices = [0, 20, 40, 60, 80, 99]
    for idx in indices:
        t = time_steps[idx]
        cond = conductivity[idx]
        eff = max(min(signal_fidelity[idx], 94.9), 88.0) # ограничение < 95%
        res_val = r_base + delta_r[idx]
        results.append({
            "Time_s": round(t, 1),
            "Resistance_kOhm": round(res_val, 2),
            "Conductivity_mS": round(cond * 1000, 3),
            "Gas_Conc_ppm": c_gas,
            "Channel_Efficiency_pct": round(eff, 2),
            "Thermal_Dissipation_mW": round(1.2 + 0.001 * t, 2)
        })
        
    return results

data = simulate_oe_gcn_node()

print("Time_s | Resistance_kOhm | Conductivity_mS | Gas_Conc_ppm | Channel_Efficiency_pct | Thermal_Dissipation_mW")
print("-" * 105)
for row in data:
    print(f"{row['Time_s']:<6} | {row['Resistance_kOhm']:<15} | {row['Conductivity_mS']:<15} | {row['Gas_Conc_ppm']:<14} | {row['Channel_Efficiency_pct']:<22} | {row['Thermal_Dissipation_mW']}")

# Графовая сеть узлов по кабелю
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
print(f"\n[NETWORK TOPOLOGY]: Узлов в оптической сети: {G.number_of_nodes()}, Рёбер связи: {G.number_of_edges()}")
print(f"[METRIC]: Средний коэффициент кластеризации сети: {nx.average_clustering(G):.4f}")