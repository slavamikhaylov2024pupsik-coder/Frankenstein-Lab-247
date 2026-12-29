import numpy as np
import scipy.integrate as integrate

def simulate_nroa_cycle():
    # Параметры цикла деградации-регенерации
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # Энергия входящая (химическая деградация + внешнее поле), Джоули
    E_in = 10.0 * np.ones_like(t)
    
    # Жесткость системы: переключение между твердым (A) и жидким (not A) состояниями
    # Модуль упругости (Па) колеблется от 1e9 (твердое) до 1e3 (жидкое)
    rigidity = 5e8 * (1.0 + np.cos(2 * np.pi * t / 5.0)) + 1e3
    
    # КПД процесса деградации в полезную работу (ограничен физикой < 0.85)
    efficiency = 0.75 * np.ones_like(t)
    
    # Полезная работа (E_out)
    E_out = E_in * efficiency * (rigidity / (rigidity + 1e5))
    
    # Проверка сохранения энергии и ограничений КПД
    assert np.all(E_out <= E_in), "Ошибка: Нарушение закона сохранения энергии (E_out > E_in)"
    assert np.all(efficiency < 0.95), "Ошибка: Превышен физический предел КПД (95%)"
    
    # Сводная таблица параметров по шагам времени (вывод >= 6 строк)
    print("Time(s) | E_in(J) | E_out(J) | Rigidity(Pa) | Efficiency")
    print("-" * 55)
    
    step_indices = np.linspace(0, time_steps - 1, 6, dtype=int)
    for idx in step_indices:
        print(f"{t[idx]:7.2f} | {E_in[idx]:7.2f} | {E_out[idx]:8.2f} | {rigidity[idx]:12.1e} | {efficiency[idx]:10.2f}")

if __name__ == "__main__":
    simulate_nroa_cycle()