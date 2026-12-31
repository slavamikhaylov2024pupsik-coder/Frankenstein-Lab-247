import numpy as np
from scipy.integrate import odeint, trapezoid

def model_system():
    # Параметры системы
    Delta_H_deg = 500  # Дж/г (Энергия деградации полимера)
    efficiency = 0.18   # КПД преобразования химической энергии в электрическую (18%)
    dt = 0.1            # Шаг времени (дни)
    total_time = 60     # Период наблюдения (дни)
    
    # Массив времени
    t = np.linspace(0, total_time, 100)
    
    # Функция скорости деградации (зависит от "старения" интерфейса)
    def degradation_rate(m, t):
        k = 0.05 * (1 + 0.1 * np.sin(t/5)) # Константа скорости с учетом внешних факторов
        return -k * m

    # Начальная масса полимера (г)
    M0 = 1.0
    M = odeint(degradation_rate, M0, t).flatten()
    
    # Расчет генерируемой мощности (мВт) и энергии
    dM_dt = np.gradient(M, t)
    P_gen = -efficiency * dM_dt * Delta_H_deg * (1000 / 86400) # Перевод в мВт
    
    # Моделирование ошибки нейропротеза (Domain Shift)
    # Без адаптации ошибка растет с деградацией
    error_no_adapt = (M0 - M) / M0
    
    # С адаптацией (энергия тратится на переобучение SNN)
    # Скорость обучения пропорциональна P_gen
    learning_rate_const = 0.85
    adaptation = np.cumsum(P_gen * learning_rate_const * dt)
    error_with_adapt = error_no_adapt * np.exp(-adaptation)
    
    # Проверка закона сохранения энергии (КПД < 95%)
    total_energy_out = trapezoid(P_gen, t * 86400) / 1000 # Дж
    total_energy_in = (M0 - M[-1]) * Delta_H_deg
    real_efficiency = total_energy_out / total_energy_in if total_energy_in > 0 else 0
    
    # Формирование таблицы результатов
    print(f"{'День':<10} | {'Масса (г)':<12} | {'P_gen (мВт)':<12} | {'Ошибка (Без)':<12} | {'Ошибка (Адапт)':<15}")
    print("-" * 75)
    
    indices = np.linspace(0, len(t)-1, 8, dtype=int)
    for i in indices:
        print(f"{t[i]:<10.1f} | {M[i]:<12.4f} | {P_gen[i]:<12.4f} | {error_no_adapt[i]:<12.4f} | {error_with_adapt[i]:<15.4f}")
    
    print("-" * 75)
    print(f"Итоговая эффективность преобразования: {real_efficiency*100:.2f}%")
    print(f"Энергетический баланс соблюден: {real_efficiency < 0.95}")

if __name__ == "__main__":
    model_system()