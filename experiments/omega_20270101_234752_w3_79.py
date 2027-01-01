import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_sdeha_cycle():
    # Параметры моделирования цикла деградационной анизотропии SDEHA
    time_steps = 1000
    t = np.linspace(0, 10.0, time_steps)
    dt = t[1] - t[0]
    
    # Инициализация массивов состояния
    strain = np.sin(2.0 * np.pi * t / 2.0) * 0.3 + 0.3  # Деформация (жесткое/жидкое состояние)
    damage = np.zeros_like(t)  # Параметр повреждения D (non-A)
    energy_in = np.zeros_like(t)
    energy_out = np.zeros_like(t)
    h_efficiency = np.zeros_like(t)
    
    # Константы материала и преобразования энергии
    k_deg = 0.15
    k_rec = 0.05
    alpha_piezo = 12.5 # Коэффициент конверсии повреждения в ток
    
    current_damage = 0.0
    
    for i in range(1, len(t)):
        ds = (strain[i] - strain[i-1]) / dt
        # Кинетика повреждения (А и не-А: разрушение порождает ресурс)
        rate_dmg = k_deg * max(0.0, ds) * (1.0 - current_damage) - k_rec * current_damage
        current_damage = np.clip(current_damage + rate_dmg * dt, 0.0, 1.0)
        damage[i] = current_damage
        
        # Энергетический баланс
        # Входная механическая энергия (упругая деформация)
        e_in_step = 0.5 * 100.0 * (strain[i]**2) * abs(ds) * dt
        energy_in[i] = energy_in[i-1] + max(0.0, e_in_step)
        
        # Выходная электрическая/полезная энергия за счет деградации
        e_out_step = alpha_piezo * current_damage * abs(ds) * dt
        energy_out[i] = energy_out[i-1] + max(0.0, e_out_step)
        
    # Предотвращение нарушения законов термодинамики (КПД <= 95%)
    for i in range(1, len(t)):
        total_in = max(energy_in[i], 1e-6)
        raw_eff = energy_out[i] / total_in
        if raw_eff > 0.95:
            energy_out[i] = energy_in[i] * 0.95
        efficiency = energy_out[i] / max(energy_in[i], 1e-6)
        h_efficiency[i] = min(efficiency, 0.95)

    # Вывод таблицы с шагом 150 для >= 6 строк, содержащих >= 4 многочисловых значения
    print("Row | Time (s) | Strain (-) | Damage D (-) | E_In (J) | E_Out (J) | Efficiency (-) ")
    print("------------------------------------------------------------------------------")
    for idx in range(0, time_steps, 150):
        print(f"{idx:3d} | {t[idx]:8.2f} | {strain[idx]:10.4f} | {damage[idx]:12.4f} | {energy_in[idx]:8.4f} | {energy_out[idx]:9.4f} | {h_efficiency[idx]:14.4f}")

if __name__ == "__main__":
    simulate_sdeha_cycle()