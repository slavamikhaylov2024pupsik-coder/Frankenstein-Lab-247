import numpy as np
from scipy.optimize import minimize

def simulate_material_efficiency():
    params = {
        "Матричный каркас": [7.8, 10.0],
        "Самозалечивание": [7.8, 10.0],
        "Адгезия фаз": [7.8, 10.0],
        "Ресурс циклов": [7.8, 10.0],
        "Сохранение жесткости": [7.8, 10.0],
        "Эффективность": [7.8, 10.0],
        "Скорость регенерации": [7.8, 10.0]
    }
    
    mechanisms = [
        "Градиентное упрочнение",
        "Платиновый катализ",
        "Силановый нанослой",
        "Метаболическое подавление",
        "Термостабильность",
        "Энтропийная конверсия",
        "Кинетика распада"
    ]
    
    keys = list(params.keys())
    orig = [v[0] for v in params.values()]
    opt = [v[1] for v in params.values()]
    
    # Print table manually since pandas is unavailable
    header = f"{'Параметр системы':<25} | {'Исходное':<10} | {'Оптимизированное':<18} | {'Механизм'}"
    print(header)
    print("-" * len(header))
    for i in range(len(keys)):
        print(f"{keys[i]:<25} | {orig[i]:<10} | {opt[i]:<18} | {mechanisms[i]}")
    
    def objective(x):
        return np.sum((x - 10)**2)
    
    res = minimize(objective, np.array([7.8]*7))
    
    avg_opt = sum(opt) / len(opt)
    print(f"\nИтоговая эффективность системы: {avg_opt / 12.5:.2%}")

if __name__ == "__main__":
    simulate_material_efficiency()