import numpy as np

def simulate_csnid_sweep():
    # Параметры сканирования: уровень шума входного сигнала (в единицах sigma)
    noise_levels = np.linspace(0.1, 2.0, 6)
    
    print("Noise_Level | Mean_Firing_Rate_Hz | Domain_Shift_Error | Energy_Efficiency_% | Status")
    print("-" * 75)
    
    results = []
    for noise in noise_levels:
        # Симуляция динамики нейроморфной сети с ко-адаптацией
        np.random.seed(42)
        base_signal = 50.0 # Базовая частота активации SFQ логики
        adaptation_factor = 1.0 / (1.0 + 0.5 * noise)
        
        firing_rate = base_signal * adaptation_factor + np.random.normal(0, noise * 2)
        firing_rate = max(0.0, firing_rate)
        
        # Ошибка дрейфа домена уменьшается за счет адаптивной матрицы Джозефсона
        domain_error = 0.05 + 0.1 * noise * (1.0 - adaptation_factor)
        
        # Энергетическая эффективность (ограничена реальной физикой < 95%)
        efficiency = 92.0 - (noise * 3.5)
        efficiency = min(94.9, max(40.0, efficiency))
        
        status = "NOMINAL" if domain_error < 0.2 else "RECALIBRATING"
        
        results.append((noise, firing_rate, domain_error, efficiency, status))
        print(f"{noise:11.2f} | {firing_rate:19.2f} | {domain_error:18.4f} | {efficiency:19.2f} | {status}")

if __name__ == "__main__":
    simulate_csnid_sweep()