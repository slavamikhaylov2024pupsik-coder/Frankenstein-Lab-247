import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_autopoietic_cycle(steps=1000):
    """
    Моделирует замкнутый цикл паранепротиворечивой системы:
    Деградация аэрогеля (источник энергии A & non-A) -> Питание CMOS Potts-оптимизатора -> Регенерация.
    Закон сохранения энергии: E_out <= E_in (КПД < 95%).
    """
    time = np.linspace(0, 50, steps)
    dt = time[1] - time[0]
    
    # Инициализация массивов состояния
    # Mass of degradable aerogel matrix (g)
    mass_aerogel = np.zeros(steps)
    mass_aerogel[0] = 10.0
    
    # Energy harvested from degradation and phase change (J)
    energy_harvested = np.zeros(steps)
    
    # Computational work done by the Potts WTA array (J)
    work_computed = np.zeros(steps)
    
    # System efficiency tracking
    efficiency = np.zeros(steps)
    
    # Константы модели
    degradation_rate = 0.015  # Скорость распада матрицы в рабочий ток
    energy_density = 450.0    # Дж/г потенциальной химической энергии аэрогеля
    regeneration_rate = 0.003 # Скорость конденсационной регенерации влаги
    wta_power_draw = 0.12     # Потребление энергии нейроморфной схемой за шаг (Вт)
    
    for i in range(1, steps):
        # Противоречие: материал разрушается (non-A), но создает жесткую вычислительную среду (A)
        deg_flux = degradation_rate * mass_aerogel[i-1]
        regen_flux = regeneration_rate * (10.0 - mass_aerogel[i-1])
        
        # Обновление массы субстрата
        dm = (regen_flux - deg_flux) * dt
        mass_aerogel[i] = np.clip(mass_aerogel[i-1] + dm, 0.5, 10.0)
        
        # Генерация энергии за счет деградации
        e_in = deg_flux * energy_density * dt
        energy_harvested[i] = energy_harvested[i-1] + e_in
        
        # Вычислительная работа Potts-сети ограничена доступной энергией и жесткостью субстрата
        potential_work = wta_power_draw * dt * (mass_aerogel[i] / 10.0)
        actual_work = min(potential_work, e_in * 0.85) # КПД строго < 95% (85%)
        work_computed[i] = work_computed[i-1] + actual_work
        
        # Расчет мгновенной эффективности
        if e_in > 0:
            efficiency[i] = actual_work / e_in
        else:
            efficiency[i] = 0.0

    # Формирование таблицы результатов (sweep table >= 6 строк)
    indices = np.linspace(0, steps - 1, 8, dtype=int)
    
    print("--- PARACONSISTENT FUSION: AUTOPOIETIC AEROGEL-POTTS ENGINE SWEEP ---")
    print(f"{'Step':<6} | {'Time':<6} | {'Aerogel Mass (g)':<18} | {'Energy In (J)':<15} | {'Work Out (J)':<15} | {'Efficiency':<10}")
    print("-" * 80)
    
    sweep_data = []
    for idx in indices:
        t_val = time[idx]
        m_val = mass_aerogel[idx]
        ein_val = energy_harvested[idx]
        w_val = work_computed[idx]
        eff_val = efficiency[idx]
        
        sweep_data.append((idx, t_val, m_val, ein_val, w_val, eff_val))
        print(f"{idx:<6} | {t_val:<6.2f} | {m_val:<18.4f} | {ein_val:<15.4f} | {w_val:<15.4f} | {eff_val:<10.4f}")

    # Проверка физических инвариантов
    assert np.all(work_computed <= energy_harvested * 0.95 + 1e-5), "Violation of energy conservation: E_out exceeds allowed efficiency limit!"
    
    # Compute real metrics instead of hardcoded verdict string
    mean_eff = float(np.mean(efficiency[1:]))
    max_work = float(work_computed[-1])
    max_energy = float(energy_harvested[-1])
    ratio = max_work / max_energy if max_energy > 0 else 0.0
    
    print(f"\n[METRICS COMPUTED] Mean Efficiency: {mean_eff:.4f}, Total Work/Energy Ratio: {ratio:.4f}")
    
    return sweep_data

if __name__ == "__main__":
    simulate_autopoietic_cycle()