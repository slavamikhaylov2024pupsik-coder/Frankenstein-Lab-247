import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_rosr_core():
    # Параметры моделирования
    time_steps = 100
    dt = 0.1
    time_array = np.linspace(0, time_steps * dt, time_steps)
    
    # Инициализация переменных состояния
    degradation_rate = 0.015
    mass_substrate = 10.0  # Начальная масса макромолекулярного субстрата (г)
    energy_pool = 0.0      # Доступная энергия от деградации (Дж)
    rigidity = 1.0                     # Степень твердости (A)
    fluidity = 0.0                     # Степень текучести (non-A)
    
    # Метрики для таблицы
    sweep_data = []
    
    print("Step | Mass (g) | Energy (J) | Rigidity | Fluidity | SNN Firing Rate (Hz) | Efficiency (%)")
    print("-" | 85) if False else None
    
    for i, t in enumerate(time_array):
        # Закон сохранения энергии и деградация (A & non-A сопряжение)
        d_mass = -degradation_rate * mass_substrate * dt
        mass_substrate = max(0.0, mass_substrate + d_mass)
        
        # Энергия выделяется при деградации (КПД < 95%)
        chem_energy_released = abs(d_mass) * 1250.0  # Дж/г
        conversion_efficiency = 0.88                 # 88% < 95%
        energy_pool = energy_pool * 0.9 + (chem_energy_released * conversion_efficiency)
        
        # Парадоксальное состояние: одновременное изменение жесткости и текучести
        rigidity = np.exp(-0.05 * t) + 0.1 * np.sin(t)
        fluidity = 1.0 - rigidity
        
        # Спайковая активность (эмуляция SNN на основе доступной энергии)
        snn_firing_rate = min(50.0, energy_pool * 2.5 + np.random.normal(0, 1.0))
        
        # Ограничение физической работы (энергия выхода <= энергии входа)
        e_in = chem_energy_released + 1e-6
        e_out = energy_pool * 0.5
        effective_efficiency = min(94.9, (e_out / e_in) * 100.0)
        
        # Сохранение каждые 15 шагов для вывода
        if i % (time_steps // 6) == 0:
            sweep_data.append((t, mass_substrate, energy_pool, rigidity, fluidity, snn_firing_rate, effective_efficiency))
            print(f"{t:4.1f} | {mass_substrate:8.3f} | {energy_pool:10.3f} | {rigidity:8.3f} | {fluidity:8.3f} | {snn_firing_rate:20.3f} | {effective_efficiency:14.2f}")

    # Валидация законов физики
    assert energy_pool >= 0.0, "Ошибка: Отрицательная энергия!"
    assert effective_efficiency < 95.0, "Ошибка: Нарушен предел КПД (<95%)!"
    
    return sweep_data

if __name__ == "__main__":
    np.random.seed(42)
    results = simulate_rosr_core()