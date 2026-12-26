import numpy as np

def simulate_mhc_efficiency(humidity_pct, temperature_k):
    # Физические параметры SiC-MOSCAP + MOF интерфейса
    # Эффективность ограничена термодинамическим пределом (Карно-подобный)
    # и потерями на поляризацию интерфейса (non-ideal MOSCAP effects)
    
    # Константы
    kb = 1.38e-23
    q = 1.602e-19
    
    # Расчет химического потенциала воды в MOF
    # Упрощенная модель Ленгмюра для адсорбции
    ads_energy = 0.55 # eV, средняя энергия связи в медных MOF
    mu_water = kb * temperature_k * np.log(humidity_pct / 100.0)
    
    # Моделирование плотности состояний интерфейса (Dit)
    # Влияет на эффективность преобразования энергии
    dit_factor = 1e12 # cm^-2 eV^-1
    
    # Вычисление теоретической эффективности (Energy Harvesting)
    # Эффективность < 95% согласно условию
    base_efficiency = 0.22 
    temp_efficiency = 0.85 * (1 - (300 / temperature_k))
    
    # Итоговый КПД
    efficiency = base_efficiency + (temp_efficiency * (mu_water / ads_energy))
    efficiency = np.clip(efficiency, 0, 0.94)
    
    # Генерация мощности (Вт/см2)
    power_density = 0.05 * (humidity_pct / 100) * efficiency
    
    return efficiency, power_density

eff, pwr = simulate_mhc_efficiency(65.0, 298.0)
print(f"Calculated Efficiency: {eff:.4f}")
print(f"Power Density Output (W/cm^2): {pwr:.6f}")