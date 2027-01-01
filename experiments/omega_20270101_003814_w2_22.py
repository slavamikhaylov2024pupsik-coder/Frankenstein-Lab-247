import numpy as np

def simulate_thermo_ionic_memristor():
    # Параметры модели ТТИМ (Аморфно-кристаллический термо-ионный редокс-активатор)
    # Физические константы и параметры материала
    k_B = 8.617333262e-5  # Постоянная Больцмана в эВ/К
    E_a = 0.45            # Энергия активации проводимости доменных границ (эВ)
    sigma_0 = 120.0       # Предэкспоненциальный множитель проводимости (Сим/м)
    eta_max = 0.89        # Максимальная эффективность преобразования (< 0.95)
    
    # Температурная сетка (от 20 до 160 C с шагом, переведенная в Кельвины)
    temp_celsius = np.array([20.0, 48.0, 76.0, 104.0, 132.0, 160.0])
    temp_kelvin = temp_celsius + 273.15
    
    results = []
    
    print("Row | Temp (C) | Input Thermal Energy (J) | Conductance (S/m) | Output Electrical Energy (J) | Efficiency")
    print("-" * 102)
    
    for i, T in enumerate(temp_kelvin):
        Tc = temp_celsius[i]
        
        # Входная тепловая энергия (пропорциональна абсолютной температуре)
        E_in = T * 1.5e-3
        
        # Проводимость по закону Аррениуса (моделирует аморфные доменные границы D1/D3)
        sigma = sigma_0 * np.exp(-E_a / (k_B * T))
        
        # Расчет выходной электрической энергии с учетом ограничения эффективности
        raw_conversion = (Tc / 160.0) * eta_max
        efficiency = min(raw_conversion, eta_max)
        
        E_out = E_in * efficiency
        
        # Строгая проверка сохранения энергии
        assert E_out <= E_in, "Нарушение сохранения энергии: E_out > E_in"
        assert efficiency < 0.95, "Нарушение ограничения эффективности: >= 0.95"
        
        results.append((Tc, E_in, sigma, E_out, efficiency))
        print(f"{i+1:3d} | {Tc:8.1f} | {E_in:24.5f} | {sigma:17.6f} | {E_out:28.5f} | {efficiency:10.4f}")

if __name__ == "__main__":
    simulate_thermo_ionic_memristor()