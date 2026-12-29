import numpy as np
from scipy.constants import Avogadro, R
import networkx as nx

def simulate_entropy_cycle():
    """
    Симуляция цикла: Жесткость (Rigid) vs Деградация (Fluid).
    Параметры основаны на свойствах h-BN и фосфорных циклов.
    """
    # Параметры системы
    temp = np.linspace(290, 450, 10)  # Температура в Кельвинах
    n_layers = 100
    h_bn_modulus = 0.8e12  # Паскали (теоретический предел h-BN)
    matrix_viscosity_initial = 1.5e3  # Па*с
    
    results = []
    
    for T in temp:
        # Энергия Гиббса для перехода P-O-P связей (упрощенно)
        # dG = dH - TdS
        dH = -25000  # J/mol
        dS = -80  # J/mol*K
        dG = dH - T * dS
        
        # Степень деградации (fluidity)
        degradation_rate = np.exp(-dG / (R * T)) / 1e5
        
        # Эффективная жесткость системы (параконсистентный баланс)
        # Система сохраняет жесткость h-BN, пока деградация матрицы питает самовосстановление
        effective_modulus = h_bn_modulus * (1 - 0.05 * np.log1p(degradation_rate))
        
        # Энергетическая эффективность преобразования энтропии в ток
        efficiency = (abs(dG) / (R * T)) * 0.12 # Коэффициент < 95%
        
        # Выходная мощность (условная)
        power_output = efficiency * (T - 273.15) * 0.45 
        
        results.append({
            "Temp_K": round(T, 2),
            "Degradation_Index": round(degradation_rate, 4),
            "Rigidity_GPa": round(effective_modulus / 1e9, 2),
            "Efficiency_%": round(efficiency * 100, 2),
            "Power_mW": round(power_output, 2),
            "Stability_Status": "STABLE" if efficiency < 0.95 else "CRITICAL"
        })
        
    return results

# Создание графа структуры для проверки связности при деградации
def validate_structural_integrity():
    G = nx.grid_2d_graph(10, 10)
    # Случайное удаление 20% связей (имитация деградации)
    edges = list(G.edges())
    to_remove = np.random.choice(len(edges), size=int(len(edges)*0.2), replace=False)
    for idx in to_remove:
        G.remove_edge(*edges[idx])
    
    # Проверка наличия гигантской компоненты (сохранение жесткости)
    largest_cc = max(nx.connected_components(G), key=len)
    return len(largest_cc)

data = simulate_entropy_cycle()
connectivity = validate_structural_integrity()

# Печать таблицы результатов
print(f"{'Temp (K)':<10} | {'Degrad. Idx':<12} | {'Rigidity (GPa)':<15} | {'Eff. (%)':<10} | {'Power (mW)':<10} | {'Status':<10}")
print("-" * 80)
for row in data:
    print(f"{row['Temp_K']:<10} | {row['Degradation_Index']:<12} | {row['Rigidity_GPa']:<15} | {row['Efficiency_%']:<10} | {row['Power_mW']:<10} | {row['Stability_Status']:<10}")

print(f"\nСтруктурная связность после 20% деградации: {connectivity}% узлов в сети.")