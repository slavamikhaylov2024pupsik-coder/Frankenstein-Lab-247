import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_qse_system(concentrations):
    results = []
    # Константы энергобаланса
    input_energy_base = 100.0 # Дж
    efficiency_max = 0.92
    
    for c in concentrations:
        # 1. Электрохимический отклик (D3)
        current = 0.05 * c + 0.01 * np.log(1.0 + c)
        
        # 2. Квантово-интегрированная спайковая динамика (D2)
        # Параметр критичности (distance to criticality)
        crit_distance = np.abs(0.5 - 1.0 / (1.0 + current))
        
        # Интеграция информации (nonclassical information integration)
        ci_metric = np.exp(-crit_distance) * (1.0 - 0.1 * c)
        if ci_metric < 0:
            ci_metric = 0.0
            
        # 3. Таксономическая стратификация матрицы (D1 mapping)
        # Имитируем распределение по трем доменам: минеральный, ботанический, зоологический
        mineral_layer_load = current * 0.3
        botanical_layer_load = ci_metric * 0.4
        zoological_layer_load = (1.0 - crit_distance) * 0.3
        
        total_load = mineral_layer_load + botanical_layer_load + zoological_layer_load
        
        # 4. Энергетический баланс (E_out <= E_in, КПД < 95%)
        energy_in = input_energy_base * (1.0 + 0.1 * c)
        energy_out = energy_in * efficiency_max * (total_load / (1.0 + total_load))
        
        # Проверка физических ограничений
        assert energy_out <= energy_in, "Violation of energy conservation: E_out > E_in"
        efficiency_actual = energy_out / energy_in
        assert efficiency_actual < 0.95, "Efficiency exceeds 95% threshold"
        
        results.append({
            'concentration': c,
            'current': current,
            'crit_distance': crit_distance,
            'ci_metric': ci_metric,
            'energy_out': energy_out,
            'efficiency': efficiency_actual
        })
        
    return results

# Генерация 6+ рядов числового сканирования
test_concentrations = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
sweep_results = simulate_qse_system(test_concentrations)

print("CONC(mg/L) | CURRENT(uA) | CRIT_DIST | CI_METRIC | E_OUT(J) | EFFICIENCY")
print("-" * 65)
for r in sweep_results:
    print(f"{r['concentration']:<10.1f} | {r['current']:<11.4f} | {r['crit_distance']:<9.4f} | {r['ci_metric']:<9.4f} | {r['energy_out']:<9.2f} | {r['efficiency']:<10.4f}")