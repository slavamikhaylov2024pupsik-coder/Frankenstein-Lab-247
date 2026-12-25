import numpy as np

def simulate_filtration_efficiency():
    # Параметры: начальная концентрация загрязнителя (мг/л)
    initial_conc = 50.0
    
    # Коэффициент адсорбции Cu-MOFs и блокировки h-BN
    # Эффективность не превышает 95% согласно условию (реалистичный предел)
    adsorption_capacity = 0.92
    
    # Моделирование прохождения объема воды через матрицу
    volumes = np.linspace(1, 100, 10)
    # Учет деградации пор материала
    degradation = np.linspace(0.99, 0.95, 10)
    
    final_conc = initial_conc * (1 - (adsorption_capacity * degradation))
    
    print("Результаты симуляции очистки воды:")
    for v, c in zip(volumes, final_conc):
        print(f"Объем: {v:.1f} л | Остаточная концентрация: {c:.4f} мг/л")

if __name__ == "__main__":
    simulate_filtration_efficiency()