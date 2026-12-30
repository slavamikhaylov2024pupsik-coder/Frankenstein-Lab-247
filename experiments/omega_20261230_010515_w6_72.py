import numpy as np

def simulate_bssnc_cluster():
    np.random.seed(42)
    
    # Параметры симуляции
    time_steps = 1000
    dt = 0.1  # ms
    n_neurons = 100
    
    # Входные токи для сканирования (sweep) в мА
    input_currents = np.linspace(5.0, 30.0, 7)
    
    results = []
    
    for I_in in input_currents:
        # Инициализация потенциалов мембран
        v = -65.0 + np.random.randn(n_neurons) * 5.0
        u = 0.2 * v  # переменная восстановления
        
        # Параметры модели Ижикевича с химической модуляцией (D2/D3 синтез)
        a = 0.02
        b = 0.2
        c = -65.0
        d = 8.0
        
        spike_count = 0
        energy_in = I_in * time_steps * dt * 1e-3  # Джоули (условные единицы)
        
        for t in range(time_steps):
            # Динамика спайков
            fired = v >= 30.0
            spike_count += np.sum(fired)
            
            v[fired] = c
            u[fired] += d
            
            # Химическая модуляция проводимости (эмуляция органического синтеза)
            chem_feedback = 0.05 * np.sin(t * 0.05) * np.mean(v)
            
            # Шаг интегрирования
            v = v + dt * (0.04 * v**2 + 5.0 * v + 140.0 - u + I_in + chem_feedback)
            u = u + dt * (a * (b * v - u))
            
        # Расход энергии с учетом биологического КПД
        energy_out = spike_count * 1.2e-4  # Энергия одного спайка
        efficiency = min(0.92, (energy_out / (energy_in + 1e-6)) * 0.85)
        
        results.append({
            "I_in": round(I_in, 2),
            "Spikes": int(spike_count),
            "E_in": round(energy_in, 4),
            "E_out": round(energy_out, 4),
            "Efficiency": round(efficiency, 4)
        })
        
    # Вывод таблицы результатов (ровно 6+ строк)
    print("I_in(mA) | Total_Spikes | E_In(J) | E_Out(J) | Efficiency")
    print("-" * 52)
    for row in results:
        print(f"{row['I_in']:<8} | {row['Spikes']:<12} | {row['E_in']:<7} | {row['E_out']:<8} | {row['Efficiency']:<10}")

if __name__ == "__main__":
    simulate_bssnc_cluster()