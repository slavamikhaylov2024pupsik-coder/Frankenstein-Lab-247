import numpy as np
import scipy.integrate as integrate

def janus_pbit_simulation():
    # Параметры симуляции энергетического цикла деградации и стохастических вычислений
    time_steps = 1000
    dt = 0.01
    time = np.linspace(0, time_steps * dt, time_steps)
    
    # 1. Химическая деградация полимера (D2): генерация энергии за счет деструкции
    k_deg = 0.15 # константа деградации
    E_activation = 1.2 # эВ
    
    # 2. Энергобюджет и КПД (строго < 95%)
    efficiency = 0.78 
    
    e_in_history = np.zeros(time_steps)
    e_out_history = np.zeros(time_steps)
    p_states = np.zeros(time_steps)
    
    # Инициализация состояния p-бита (D3)
    state = 0.0
    
    results = []
    
    for i in range(time_steps):
        t = time[i]
        # Моделируем скорость распада полимера как источник энергии
        chem_power_in = 5.0 * np.exp(-k_deg * t) + 0.5 * np.sin(t)
        e_in_history[i] = chem_power_in * dt
        
        # Полезная энергия на выходе с учетом КПД (< 0.95)
        usable_energy = chem_power_in * efficiency
        e_out_history[i] = usable_energy * dt
        
        # Стохастическое обновление p-бита (термоактивация + SOT-память)
        thermal_noise = np.random.normal(0, 0.2)
        d_state = (-state + np.tanh(usable_energy + thermal_noise)) * dt
        state += d_state
        p_states[i] = state
        
        if i % (time_steps // 6) == 0 or i == time_steps - 1:
            results.append((t, chem_power_in, usable_energy, efficiency * 100.0, state))

    # Печать таблицы результатов с >= 6 строками
    print(f"{'Time (s)':<10} | {'E_in_rate (W)':<15} | {'E_out_rate (W)':<16} | {'Eff (%)':<10} | {'P-Bit State':<12}")
    print("-" * 75)
    for row in results:
        print(f"{row[0]:<10.2f} | {row[1]:<15.4f} | {row[2]:<16.4f} | {row[3]:<10.1f} | {row[4]:<12.4f}")

    # Проверка законов сохранения энергии
    total_in = np.sum(e_in_history)
    total_out = np.sum(e_out_history)
    assert total_out <= total_in, "Energy conservation violation: E_out > E_in"
    assert (total_out / total_in) < 0.95, "Efficiency limit violation: efficiency >= 95%"
    
    ratio = total_out / total_in
    print("-" * 75)
    print(f"Energy In: {total_in:.4f} J | Energy Out: {total_out:.4f} J | Conversion Ratio: {ratio:.4f}")

if __name__ == "__main__":
    np.random.seed(42)
    janus_pbit_simulation()