import numpy as np
from scipy.integrate import solve_ivp

def simulate_nano_carbide_reactor(laser_power_w_arr):
    """
    Симуляция энергетического баланса и эффективности субоптического лазерного реактора
    на основе графеновых наноструктур и матричного синтеза.
    
    Параметры:
    - laser_power_w_arr: массив входных мощностей лазера (Вт).
    """
    results = []
    
    # Константы модели
    T_ambient = 298.15  # Температура окружающей среды (K)
    heat_capacity = 0.5 # Дж/(г*K)
    mass_g = 1e-4       # Масса реакционной зоны (г)
    max_efficiency = 0.88 # 88% предел (менее 95%)
    
    for P_in in laser_power_w_arr:
        # Моделирование плазмонного поглощения и тепловых потерь
        # Энергия ограничена сверху входом (E_out <= E_in)
        absorption_coeff = 0.75
        optical_loss = 0.10
        
        # Эффективная полезная мощность (нагрев + фазовый переход синтеза)
        P_absorbed = P_in * absorption_coeff * (1.0 - optical_loss)
        
        # Нелинейное ограничение эффективности (тепловые потери растут с температурой)
        efficiency = max_efficiency * (1.0 / (1.0 + 0.01 * P_absorbed))
        
        E_out = P_absorbed * efficiency
        
        # Расчет установившейся температуры реакционной зоны
        # Стефана-Больцмана / конвективные потери
        thermal_resistance = 15.0 # K/W
        delta_T = P_absorbed * thermal_resistance
        T_steady = T_ambient + delta_T
        
        # Скорость синтеза карбида (условно отн. ед.)
        synthesis_rate = max(0.0, (T_steady - 400.0) * 0.005) if T_steady > 400.0 else 0.0
        
        results.append({
            "P_in": float(P_in),
            "P_absorbed": float(P_absorbed),
            "E_out": float(E_out),
            "Efficiency_%": float((E_out / P_in) * 100.0),
            "T_steady_K": float(T_steady),
            "Synthesis_Rate": float(synthesis_rate)
        })
        
    return results

if __name__ == "__main__":
    # Свепирование входной мощности лазера от 1.0 до 6.0 Вт с шагом 1.0 Вт (6 строк)
    input_powers = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    sweep_data = simulate_nano_carbide_reactor(input_powers)
    
    # Вывод результатов в виде таблицы (>= 6 строк)
    header = f"{'P_in (W)':<10} | {'P_abs (W)':<10} | {'E_out (W)':<10} | {'Eff (%)':<10} | {'T_eq (K)':<10} | {'Syn_Rate':<10}"
    print(header)
    print("-" * len(header))
    
    for row in sweep_data:
        print(f"{row['P_in']:<10.2f} | "
              f"{row['P_absorbed']:<10.2f} | "
              f"{row['E_out']:<10.2f} | "
              f"{row['Efficiency_%']:<10.2f} | "
              f"{row['T_steady_K']:<10.2f} | "
              f"{row['Synthesis_Rate']:<10.4f}")