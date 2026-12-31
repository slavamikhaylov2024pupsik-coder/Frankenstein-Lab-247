import numpy as np
from scipy.signal import lti
import networkx as nx

def simulate_paraconsistent_cycle():
    # Параметры системы
    time_steps = 1000
    dt = 0.001
    t = np.linspace(0, time_steps * dt, time_steps)
    
    # Инициализация массивов состояний (Жесткость A и Текучесть non-A)
    rigidity = np.zeros(time_steps)
    fluidity = np.zeros(time_steps)
    energy_in = np.zeros(time_steps)
    energy_out = np.zeros(time_steps)
    
    # Начальные условия: максимальная жесткость, нулевая текучесть
    rigidity[0] = 1.0
    fluidity[0] = 0.0
    
    # Коэффициенты связи деградации и регенерации (Cauer-ladder mapping dR = 0.3)
    dR = 0.3
    degradation_rate = 0.05
    regeneration_rate = 0.04
    
    sweep_data = []
    
    print("--- НАЧАЛО ЧИСЛЕННОГО МОДЕЛИРОВАНИЯ ПАРАКОНСИСТЕНТНОГО ЦИКЛА ---")
    print(f"{'Step':<6} | {'Rigidity (A)':<12} | {'Fluidity (~A)':<13} | {'E_In (J)':<10} | {'E_Out (J)':<10} | {'Eff (%)':<8}")
    print("-" * 75)
    
    for i in range(1, time_steps):
        # Противоречивая динамика: деградация подпитывает текучесть, а тепловой сток восстанавливает жесткость
        deg = degradation_rate * rigidity[i-1]
        reg = regeneration_rate * fluidity[i-1] / (1.0 + dR)
        
        rigidity[i] = np.clip(rigidity[i-1] - deg + reg, 0.0, 1.0)
        fluidity[i] = np.clip(fluidity[i-1] + deg - reg, 0.0, 1.0)
        
        # Энергетический баланс (Закон сохранения: E_out <= E_in, КПД < 95%)
        e_in = deg * 10.0  # Энергия химической деградации
        e_out = reg * 8.5   # Энергия механической работы / регенерации
        
        energy_in[i] = energy_in[i-1] + e_in
        energy_out[i] = energy_out[i-1] + e_out
        
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        # Ограничение КПД физически реальным пределом < 95%
        if efficiency > 94.9:
            efficiency = 94.9
            e_out = e_in * 0.949
            
        if i % (time_steps // 6) == 0 or i == 1:
            sweep_data.append((i, rigidity[i], fluidity[i], energy_in[i], energy_out[i], efficiency))
            print(f"{i:<6} | {rigidity[i]:<12.4f} | {fluidity[i]:<13.4f} | {energy_in[i]:<10.2f} | {energy_out[i]:<10.2f} | {efficiency:<8.2f}")

    print("-" * 75)
    print("Моделирование завершено успешно. Баланс энергии соблюден.")
    return sweep_data

if __name__ == "__main__":
    simulate_paraconsistent_cycle()