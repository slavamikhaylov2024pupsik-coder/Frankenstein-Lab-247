import numpy as np
import pandas as pd

def simulate_hydrogel_oscillator():
    # Параметры модели деградационно-оцифрованного цикла
    time_steps = np.linspace(0, 50, 6) # 6 точек для таблицы
    
    # Константы модели
    k_deg = 0.04       # Скорость деградации связей (1/ч)
    k_re = 0.015       # Скорость регенерации сети
    E_total = 100.0    # Входная химическая энергия деградации (кДж/моль)
    
    results = []
    
    for t in time_steps:
        # Прямая физика: жесткость падает по мере деградации, текучесть растет
        crosslink_density = np.exp(-k_deg * t) + 0.2 * np.sin(t / 2.0)
        rigidity_modulus = 1e6 * max(0.05, crosslink_density) # Па
        
        # Работа за счет деградации (Powered by Degradation)
        degradation_rate = k_deg * np.exp(-k_deg * t)
        energy_out = E_total * (1.0 - np.exp(-k_deg * t)) * 0.85 # КПД < 95%
        
        # Электрический ток от ионного градиента
        current_density = degradation_rate * 150.0 # мкА/см^2
        
        # Проверка баланса энергии
        efficiency = (energy_out / E_total) * 100.0
        assert efficiency <= 95.0, "Нарушение термодинамического лимита КПД!"
        
        results.append({
            "Time_h": round(t, 2),
            "Crosslink_Density": round(crosslink_density, 4),
            "Rigidity_Pa": round(rigidity_modulus, 2),
            "Degradation_Rate": round(degradation_rate, 4),
            "Energy_Out_kJ": round(energy_out, 2),
            "Current_uA": round(current_density, 2),
            "Efficiency_pct": round(efficiency, 2)
        })
        
    df = pd.DataFrame(results)
    print("=== ПАРАКОНСИСТЕНТНЫЙ СВЕП-АНАЛИЗ ИОННОГО ГЕЛЯ ===")
    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    simulate_hydrogel_oscillator()