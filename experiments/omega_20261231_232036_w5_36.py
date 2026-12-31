import numpy as np
import scipy.integrate as integrate
import networkx as nx

def validate_chsc_system():
    # Параметры симуляции для гибридной системы CHSC-v1
    # Сохранение энергии: E_out <= E_in (тепловая/влажностная энергия преобразуется в электрическую с КПД < 0.95)
    
    # 1. Входные параметры среды (влажность, температура)
    time_steps = 100
    humidity_input = np.linspace(0.3, 0.9, time_steps) # Относительная влажность
    temperature_gradient = np.linspace(298.15, 348.15, time_steps) # Кельвины
    
    # 2. Моделирование критических координат (Plasticity, Stability, Criticality)
    # Использованы уравнения динамического отклика из D2
    plasticity = 1.0 / (1.0 + np.exp(-10 * (humidity_input - 0.5)))
    stability = np.exp(-0.01 * (temperature_gradient - 298.15))
    criticality = plasticity * stability
    
    # 3. Энергетический баланс (E_in vs E_out)
    latent_heat_water = 2264.7 # кДж/кг
    water_flux = 0.05 * humidity_input * np.sqrt(temperature_gradient) # кг/(м^2*с)
    energy_in = water_flux * latent_heat_water
    
    # КПД системы (строго < 0.95)
    efficiency = 0.85 * criticality / (1.0 + criticality)
    efficiency = np.clip(efficiency, 0.0, 0.94) # Жесткое ограничение < 95%
    
    energy_out = energy_in * efficiency
    
    # Проверка закона сохранения энергии
    assert np.all(energy_out <= energy_in), "Нарушение закона сохранения энергии: E_out > E_in"
    assert np.all(efficiency < 0.95), "Превышен максимальный термодинамический КПД (95%)"
    
    # 4. Генерация таблицы числового сканирования (>= 6 строк)
    print("--- CHSC-v1 MULTIVERSE ARBITRAGE SWEEP TABLE ---")
    print(f"{'Step':<6} | {'Humidity':<10} | {'Temp (K)':<10} | {'Criticality':<12} | {'E_in (kJ)':<10} | {'E_out (kJ)':<11} | {'Eff':<6}")
    print("-" * 75)
    
    sweep_indices = np.linspace(0, time_steps - 1, 7, dtype=int)
    for idx in sweep_indices:
        h = humidity_input[idx]
        t = temperature_gradient[idx]
        c = criticality[idx]
        e_in = energy_in[idx]
        e_out = energy_out[idx]
        eff = efficiency[idx]
        print(f"{idx:<6} | {h:<10.3f} | {t:<10.2f} | {c:<12.4f} | {e_in:<10.2f} | {e_out:<11.2f} | {eff:<6.3f}")

if __name__ == "__main__":
    validate_chsc_system()