import numpy as np
from scipy import stats

def simulate_neuro_controller_sweep():
    # Параметры системы (Constants)
    N_NEURONS = 100
    TIME_STEPS = 1000
    DT = 0.001  # 1ms
    ENERGY_COST_PER_SPIKE = 1e-9  # Joules
    LEAK_POWER = 1e-6  # Watts
    MAX_EFFICIENCY = 0.95

    # Генерация сценариев (Sweep Table)
    # Сценарии: разный уровень доменного сдвига (шума) и входной энергии
    noise_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    input_energies = [1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4]
    
    results = []

    for i in range(len(noise_levels)):
        noise = noise_levels[i]
        e_in = input_energies[i]
        
        # Симуляция активности нейронов (SNN Proxy)
        # Spike frequency depends on energy and noise
        base_freq = (e_in / ENERGY_COST_PER_SPIKE) / (N_NEURONS * TIME_STEPS * DT)
        actual_freq = base_freq * (1.0 - noise * 0.5) 
        
        total_spikes = int(actual_freq * N_NEURONS * TIME_STEPS * DT)
        e_spike_total = total_spikes * ENERGY_COST_PER_SPIKE
        e_leak_total = LEAK_POWER * (TIME_STEPS * DT)
        
        e_out = e_spike_total + (e_leak_total * 0.1) # Энергия полезного сигнала
        total_consumed = e_spike_total + e_leak_total
        
        # Проверка термодинамики
        if total_consumed > e_in:
            # Масштабирование при нехватке энергии (Physics constraint)
            total_consumed = e_in
            e_out = total_consumed * 0.9  # Max efficiency limit
            
        efficiency = e_out / e_in
        if efficiency > MAX_EFFICIENCY:
            efficiency = MAX_EFFICIENCY
            e_out = e_in * efficiency

        # Метрика персистентности (Persistence Index) - D1/D2 core
        persistence_idx = 1.0 - (noise / (1.0 + actual_freq * 0.01))
        
        results.append({
            "Noise_Lvl": noise,
            "E_In_uJ": e_in * 1e6,
            "E_Out_uJ": e_out * 1e6,
            "Efficiency": efficiency,
            "Spike_Rate_Hz": actual_freq,
            "Persistence": persistence_idx
        })

    # Вывод таблицы
    header = "{:<10} | {:<10} | {:<10} | {:<10} | {:<12} | {:<10}".format(
        "Noise", "E_In(uJ)", "E_Out(uJ)", "Eff", "Freq(Hz)", "Persist"
    )
    print(header)
    print("-" * len(header))
    
    for r in results:
        print("{:<10.2f} | {:<10.2f} | {:<10.2f} | {:<10.3f} | {:<12.1f} | {:<10.3f}".format(
            r["Noise_Lvl"], r["E_In_uJ"], r["E_Out_uJ"], r["Efficiency"], r["Spike_Rate_Hz"], r["Persistence"]
        ))

if __name__ == "__main__":
    # Физическая валидация нейроморфного ядра
    simulate_neuro_controller_sweep()