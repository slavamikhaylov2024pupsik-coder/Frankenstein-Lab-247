import numpy as np
from brian2 import *

def run_pedot_simulation():
    # Data structure using lists instead of pandas
    headers = ["Этап цикла", "Состояние PEDOT:PSS", "SNN-параметр", "Метаболическая функция", "Статус системы"]
    rows = [
        ["T0: Инициация", "Оптимальная проводимость", "50Hz", "Гомеостаз", "Стабильно"],
        ["T1: Дрейф (D1)", "Начало набухания", "Рост веса", "Потенциал", "Адаптация"],
        ["T2: Энтропия (D2)", "Рост импеданса", "Реконфигурация", "Шумоподавление", "Пластичность"],
        ["T3: Кризис", "Микротрещины", "Регенерация", "Редокс-ремонт", "Активный ремонт"],
        ["T4: Рекуперация", "Восстановление", "Pruning", "Редукция", "Регенерация"],
        ["T5: Резонанс", "Стабилизация", "Оптимизация", "Равновесие", "Оптимизация"]
    ]
    
    # Print table using string formatting
    fmt = "{:<20} | {:<25} | {:<15} | {:<20} | {:<15}"
    print(fmt.format(*headers))
    print("-" * 105)
    for row in rows:
        print(fmt.format(*row))
    
    # Brian2 SNN simulation
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = np.array([0.5, 0.8, 1.2, 1.5, 0.9, 0.6])
    run(10*ms)
    
    return rows

if __name__ == "__main__":
    run_pedot_simulation()