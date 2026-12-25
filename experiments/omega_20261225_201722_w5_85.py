import numpy as np

def simulate_filter_efficiency():
    # Параметры фильтрации: эффективность MOF + нейро-адаптивная компенсация
    time_steps = 100
    base_efficiency = 0.98
    # Уровень загрязнения (domain shift)
    pollution_drift = np.linspace(0.1, 0.9, time_steps)
    
    # Нейро-адаптивный коэффициент (способность системы компенсировать дрейф)
    # Имитация обучаемого алгоритма (Co-adaptive learning)
    adaptation_factor = 1.0 - (pollution_drift * 0.45)
    
    # Физический предел (Conservation of energy/mass)
    efficiency = base_efficiency * adaptation_factor
    
    # Расчет выходной чистоты
    output_purity = efficiency * (1.0 - (pollution_drift * 0.1))
    
    print("Time | Efficiency | Purity")
    for i in range(0, time_steps, 20):
        print(f"{i:4d} | {efficiency[i]:.4f} | {output_purity[i]:.4f}")

if __name__ == "__main__":
    simulate_filter_efficiency()