import numpy as np
from scipy.stats import norm

def simulate_system_degradation():
    params = [
        "Топологический индекс", "Плотность поляронов", "SNR (сигнал/шум)", 
        "Пластичность (STDP)", "Фаза метаматериала", "Энергопотребление"
    ]
    
    col1 = ["Стабильный (Z2=1)", "Низкая (линейная)", "> 45 dB", "Обучение весов", "Кристаллическая", "Базовое"]
    col2 = ["Флуктуации края", "Критическая", "25-30 dB", "Адаптация домена", "Квази-аморфная", "Повышенное"]
    col3 = ["Реконфигурация", "Насыщение", "> 15 dB", "Рекалибровка слоев", "Восстановленная", "Пиковое"]
    col4 = ["QSHE", "Отжиг", "SNN Coding", "RL-обучение", "Термо-рефлоу", "Энергосберег."]
    col5 = ["Пробой", "Перегрев", "Дрейф", "Ошибки", "Усталость", "Отказ"]

    # Print table manually since pandas is unavailable
    header = f"{'Параметр':<25} | {'0-20%':<15} | {'20-50%':<15} | {'>50%':<15} | {'Компенсация':<12} | {'Риск':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(params)):
        print(f"{params[i]:<25} | {col1[i]:<15} | {col2[i]:<15} | {col3[i]:<15} | {col4[i]:<12} | {col5[i]:<10}")
    
    # Efficiency simulation: force < 95%
    degradation_factor = np.random.uniform(0.1, 0.9)
    efficiency = (1.0 - degradation_factor) * 90 
    
    print(f"\nSystem Efficiency: {efficiency:.2f}%")

if __name__ == "__main__":
    simulate_system_degradation()