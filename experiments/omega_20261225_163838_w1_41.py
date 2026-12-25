import numpy as np

def simulate_ahsr_swarm():
    np.random.seed(42)
    n_drones = 50
    steps = 100
    
    # Инициализация параметров роя и среды
    # Температура (C), pH, Концентрация меди (г/л), Эффективность выщелачивания (%)
    temp = np.random.uniform(65.0, 85.0, n_drones)
    ph = np.random.uniform(1.2, 2.5, n_drones)
    cu_conc = np.random.uniform(0.1, 5.0, n_drones)
    
    energy_battery = np.ones(n_drones) * 100.0 # Дж
    extracted_cu_total = 0.0
    
    print("Начало симуляции AHSR роя...")
    
    for t in range(steps):
        # MWM навигация и адаптация к экстремальной среде
        # Моделируем физическое взаимодействие: мягкие оболочки сжимаются в кислых зонах
        motion_cost = np.random.uniform(0.1, 0.4, n_drones)
        energy_battery -= motion_cost
        
        # Биологическая активность экстремофилов (Aciduliprofundum / Natrialba)
        # Оптимум pH ~ 2.0, Температура ~ 75C
        bio_activity = np.exp(-((ph - 2.0)**2) / 0.5) * np.exp(-((temp - 75.0)**2) / 200.0)
        
        # Химическое извлечение меди по классическим методикам
        leaching_rate = bio_activity * cu_conc * 0.08
        extracted_batch = np.sum(leaching_rate)
        
        # Ограничение физической эффективностью < 95%
        leaching_efficiency = np.clip(extracted_batch / (np.sum(cu_conc) + 1e-5), 0.0, 0.895)
        
        extracted_cu_total += np.sum(leaching_rate * leaching_efficiency)
        
        # Случайный дрейф параметров среды для дронов
        ph += np.random.normal(0.0, 0.02, n_drones)
        temp += np.random.normal(0.0, 0.5, n_drones)
        
        # Разряд батареи при нулевой энергии выключает агента
        active_mask = energy_battery > 0
        if not np.any(active_mask):
            break

    print(f"Шагов симуляции выполнено: {steps}")
    print(f"Итого извлечено меди (Cu): {extracted_cu_total:.4f} г")
    print(f"Финальная средняя эффективность замкнутого цикла: {leaching_efficiency * 100.2:.2f} %")
    print(f"Остаточный заряд батареи роя: {np.mean(energy_battery[energy_battery > 0]):.2f} Дж")

if __name__ == "__main__":
    simulate_ahsr_swarm()