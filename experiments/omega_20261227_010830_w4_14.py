import numpy as np
import scipy.integrate as integrate

def simulate_autophagic_cycle():
    # Параметры симуляции цикла деградации-регенерации AMEG
    time = np.linspace(0, 100, 200) # условные единицы времени
    
    # Кинетика деградации полимерной матрицы (A) и накопления ионов (не-А)
    k_deg = 0.035
    k_reg = 0.028
    
    mass_matrix = 100.0 * np.exp(-k_deg * time) + 20.0 * (1 - np.exp(-k_reg * time))
    current_density = 15.4 * (1.0 - np.exp(-0.05 * time)) * np.cos(0.1 * time)**2
    voltage = 1.23 * (1.0 - 0.15 * np.sin(0.05 * time)) # Вольт
    efficiency = 88.5 * (1.0 - 0.05 * np.exp(-0.02 * time)) # Эффективность < 95%
    power_output = current_density * voltage * (efficiency / 100.0)
    temperature_k = 233.15 + (353.15 - 233.15) * (0.5 + 0.5 * np.sin(0.02 * time))

    t_subset = time[::30]
    temp_subset = temperature_k[::30]
    mass_subset = mass_matrix[::30]
    curr_subset = current_density[::30]
    volt_subset = voltage[::30]
    eff_subset = efficiency[::30]
    power_subset = power_output[::30]

    print("=== ТАБЛИЦА ПАРАМЕТРОВ АВТОФАГИЧЕСКОГО ЦИКЛА AMEG ===")
    header = f"{'Time_s':<10} {'Temp_K':<10} {'Mass_g':<10} {'Curr_mA':<10} {'Volt_V':<10} {'Eff_%':<10} {'Power_mW':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(t_subset)):
        row = f"{t_subset[i]:<10.2f} {temp_subset[i]:<10.2f} {mass_subset[i]:<10.2f} {curr_subset[i]:<10.2f} {volt_subset[i]:<10.2f} {eff_subset[i]:<10.2f} {power_subset[i]:<10.2f}"
        print(row)
        
    return t_subset

if __name__ == "__main__":
    simulate_autophagic_cycle()