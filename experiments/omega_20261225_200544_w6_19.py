import numpy as np

def simulate_mna_adaptation(days=30):
    # Параметры метаматериала: фазовая стабильность
    # Коэффициент адаптации к нейронному дрейфу (domain shift)
    # Эффективность системы ниже 95% (закон сохранения энергии)
    
    np.random.seed(42)
    adaptation_efficiency = 0.92
    
    # Исходная точность (до адаптации)
    accuracy = 0.65 
    
    print("Day | Adaptive Accuracy | Signal Drift")
    print("--------------------------------------")
    
    for day in range(1, days + 1):
        # Дрейф сигнала имитирует нейропластичность
        drift = np.random.normal(0, 0.05)
        
        # Улучшение точности через физическую перестройку материала
        # (магнитный переход FePSe3)
        gain = (1.0 - accuracy) * 0.15 * adaptation_efficiency
        accuracy += gain - abs(drift) * 0.5
        
        if day % 5 == 0:
            print(f"{day:3} | {accuracy:.4f}            | {drift:.4f}")

    print("--------------------------------------")
    print(f"Final System Efficiency: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    simulate_mna_adaptation()