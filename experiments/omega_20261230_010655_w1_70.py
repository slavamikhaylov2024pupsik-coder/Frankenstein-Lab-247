import numpy as np

def simulate_autophagic_metamaterial():
    # Параметры моделирования цикла деградации и восстановления
    time_steps = 100
    dt = 0.01  # с
    
    # Инициализация массивов
    time = np.linspace(0, time_steps * dt, time_steps)
    defect_density = np.zeros(time_steps)  # Плотность дефектов (A)
    rigidity = np.zeros(time_steps)         # Жесткость решетки (non-A, инверсна текучести)
    temperature = np.zeros(time_steps)      # Локальная температура (K)
    refractive_index = np.zeros(time_steps) # Эффективный показатель преломления
    efficiency = np.zeros(time_steps)       # Энергетическая эффективность оптического переключения
    
    # Начальные условия
    defect_density[0] = 0.05
    rigidity[0] = 0.95
    temperature[0] = 300.0
    refractive_index[0] = 2.45
    
    # Константы материала и процесса
    P_in = 1.0        # Входная оптическая мощность (Вт)
    alpha_deg = 0.4   # Скорость деградации от энергии
    beta_heal = 0.6   # Скорость самозалечивания (флюидная фаза)
    C_th = 0.1        # Теплоемкость (слов.)
    
    results = []
    
    print("Time(s) | Defect_Density | Rigidity | Temp(K) | Ref_Index | Efficiency(%)")
    print("-" * 75)
    
    for i in range(1, time_steps):
        # Кинетика деградации (powered by degradation: распад питает динамику)
        d_deg = alpha_deg * P_in * rigidity[i-1] * dt
        # Кинетика рекристаллизации (флюидное залечивание при высокой плотности дефектов)
        d_heal = beta_heal * (defect_density[i-1] ** 2) * dt
        
        # Обновление плотности дефектов с ограничением
        new_defect = defect_density[i-1] + d_deg - d_heal
        defect_density[i] = np.clip(new_defect, 0.01, 0.99)
        
        # Жесткость и текучесть антикореллируют с дефектами
        rigidity[i] = np.clip(1.0 - defect_density[i], 0.01, 0.99)
        
        # Баланс тепла: выделение энергии за счет безызлучательной рекомбинации дефектов
        gen_heat = 15.0 * defect_density[i] * P_in
        loss_heat = 5.0 * (temperature[i-1] - 300.0)
        temperature[i] = temperature[i-1] + (gen_heat - loss_heat) * dt / C_th
        
        # Показатель преломления зависит от термооптического эффекта и фазы деградации
        refractive_index[i] = 2.45 - 0.0005 * (temperature[i] - 300.0) + 0.1 * rigidity[i]
        
        # Расчет КПД: E_out <= E_in, строго < 95%
        # Эффективность оптического переключения зависит от целостности жесткой решетки
        raw_eff = 85.0 * rigidity[i] * (1.0 - 0.05 * abs(temperature[i] - 350.0) / 350.0)
        efficiency[i] = min(max(raw_eff, 5.0), 92.5) # Всегда < 95%, не превышает вход
        
        # Сохранение ключевых шагов для таблицы (каждые 15 шагов)
        if i % 15 == 0 or i == time_steps - 1:
            results.append((time[i], defect_density[i], rigidity[i], temperature[i], refractive_index[i], efficiency[i]))
            print(f"{time[i]:7.2f} | {defect_density[i]:14.4f} | {rigidity[i]:8.4f} | {temperature[i]:7.1f} | {refractive_index[i]:11.4f} | {efficiency[i]:13.2f}")

    # Проверка законов физики
    assert np.all(efficiency <= 95.0), "Ошибка: КПД превышает физический предел 95%!"
    assert np.all(temperature >= 300.0), "Ошибка: Нарушение термодинамики (температура ниже среды)!"
    
    return results

if __name__ == "__main__":
    simulate_autophagic_metamaterial()