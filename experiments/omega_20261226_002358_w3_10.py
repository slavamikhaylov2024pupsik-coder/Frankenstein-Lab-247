import numpy as np

def simulate_q_prf_efficiency(temp_celsius, mach_speed):
    # Константы физического предела (не более 95% эффективности)
    CARNOT_LIMIT = 0.94 
    
    # Моделирование теплового потока в мемристорном слое
    # Q = k * delta_T * Area
    heat_flux = 0.05 * (temp_celsius * 1.5)
    
    # Эффективность преобразования энергии плазмы в электричество
    # Зависимость от ионизации воздуха (Mach > 5)
    ionization_factor = np.tanh(mach_speed / 5.0)
    
    raw_power_efficiency = 0.85 * ionization_factor * CARNOT_LIMIT
    
    # Учет паразитных потерь (интерфейсные ловушки из D2)
    interface_loss = 0.07
    final_efficiency = raw_power_efficiency - interface_loss
    
    return max(0, final_efficiency)

temp = 2500.0 # Температура плазменного слоя
mach = 7.0    # Скорость аппарата

efficiency = simulate_q_prf_efficiency(temp, mach)
power_output_kw = 500 * efficiency

print("Q-PRF Simulation Results:")
print("Operating Temp (C):", temp)
print("Mach Number:", mach)
print("Net Energy Conversion Efficiency:", round(efficiency * 100, 2), "%")
print("Power Harvested (kW):", round(power_output_kw, 2))