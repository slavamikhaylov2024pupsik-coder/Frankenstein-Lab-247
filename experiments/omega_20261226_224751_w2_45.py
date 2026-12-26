import numpy as np
import networkx as nx
from scipy.spatial import distance_matrix

def simulate_pdm_system():
    np.random.seed(42)
    
    # 1. Параметры решетки и деградации (D1, D2)
    num_nodes = 32
    coords = np.random.rand(num_nodes, 3) * 10.0
    G = nx.from_numpy_array(distance_matrix(coords, coords) < 3.5)
    
    # Инициализация свойств атомов каркаса (жесткость vs деградация)
    rigidity = np.random.uniform(0.4, 0.9, num_nodes)
    degradation_rate = np.random.uniform(0.01, 0.05, num_nodes)
    
    # 2. Спайковая динамика (D3: мультиресурсная стоимость энергии, времени, данных)
    time_steps = 100
    dt = 0.1
    membrane_potential = np.zeros(num_nodes)
    threshold = 1.0
    leak = 0.05
    
    fusion_outputs = []
    efficiencies = []
    
    for t in range(time_steps):
        # Входной шум энергии (деградация как топливо)
        noise = np.random.normal(0.2, 0.05, num_nodes) * degradation_rate
        membrane_potential += noise - leak * membrane_potential
        
        # Генерация спайков (квантовый контакт / пикноядерный всплеск)
        spikes = membrane_potential >= threshold
        membrane_potential[spikes] = 0.0  # генерация сброса
        
        # Расчет эффективности параконсистентной системы
        # Одновременное наличие жесткости и текучести (деградации)
        active_rigidity = np.mean(rigidity)
        current_degradation = np.sum(degradation_rate)
        
        # Вычисление с учетом квантового контактного закона
        fusion_rate = np.sum(spikes) * active_rigidity / (1.0 + current_degradation)
        efficiency = float(np.clip(85.0 + fusion_rate * 2.5 - current_degradation * 10, 40.0, 94.5))
        
        fusion_outputs.append(fusion_rate)
        efficiencies.append(efficiency)
        
        # Эволюция деградации (структура разрушается и обновляется)
        rigidity -= degradation_rate * 0.1
        rigidity = np.clip(rigidity, 0.1, 1.0)

    # Формирование таблицы результатов (>= 6 строк)
    print("Step | Active Rigidity | Degradation Flux | Spikes Count | Fusion Rate | Efficiency (%)")
    print("-" * 75)
    
    sample_steps = [10, 30, 50, 70, 85, 95]
    table_data = []
    for s in sample_steps:
        reg_mean = np.mean(rigidity)
        deg_flux = np.sum(degradation_rate)
        spk_cnt = int(np.sum(fusion_outputs[s]))
        f_rate = fusion_outputs[s]
        eff = efficiencies[s]
        print(f"{s:4d} | {reg_mean:15.4f} | {deg_flux:16.4f} | {spk_cnt:12d} | {f_rate:11.4f} | {eff:14.2f}")
        table_data.append((s, reg_mean, deg_flux, spk_cnt, f_rate, eff))
        
    return table_data

if __name__ == "__main__":
    simulate_pdm_system()