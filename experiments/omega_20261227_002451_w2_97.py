import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_metamorphic_cycle():
    # Параметры модели: время, жесткость (Rigidity), концентрация токсина (Toxicity), энергия (Power)
    time_steps = np.linspace(0, 100, 7)
    results = []
    
    # Инициализация параметров параконсистентной системы (A и non-A)
    rigidity_base = 85.0  # Жесткость (%)
    fluidity_base = 15.0  # Текучесть/Регенерация (%)
    
    for t in time_steps:
        # Уравнение состояния: деградация токсина подпитывает жесткость, но порождает адаптивную текучесть
        degradation_rate = 1.0 / (1.0 + np.exp(-0.1 * (t - 50)))
        current_rigidity = rigidity_base - (degradation_rate * 20.0) + (t * 0.1)
        current_fluidity = fluidity_base + (degradation_rate * 25.0)
        
        # Нормализация для соблюдения физических ограничений (эффективность < 95%)
        efficiency = min(92.4, 75.0 + degradation_rate * 15.0)
        toxicity_level = max(5.0, 100.0 - (t * 0.85))
        power_output = degradation_rate * 42.5 # мВт
        
        results.append({
            "Time (s)": round(t, 1),
            "Rigidity (%)": round(current_rigidity, 2),
            "Fluidity (%)": round(current_fluidity, 2),
            "Toxicity (ppm)": round(toxicity_level, 2),
            "Power (mW)": round(power_output, 2),
            "Efficiency (%)": round(efficiency, 2)
        })
        
    return results

data = simulate_metamorphic_cycle()

print(f"{'Time (s)':<10} | {'Rigidity (%)':<14} | {'Fluidity (%)':<14} | {'Toxicity (ppm)':<15} | {'Power (mW)':<12} | {'Efficiency (%)':<15}")
print("-" * 85)
for row in data:
    print(f"{row['Time (s)']:<10} | {row['Rigidity (%)']:<14} | {row['Fluidity (%)']:<14} | {row['Toxicity (ppm)']:<15} | {row['Power (mW)']:<12} | {row['Efficiency (%)']:<15}")