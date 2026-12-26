import numpy as np

def simulate_healing_efficiency(crack_depth_mm, temp_celsius):
    # Константы материала
    initial_efficiency = 0.92
    
    # Зависимость скорости заживления от температуры (Аррениус-подобная)
    activation_energy = 5000 
    gas_constant = 8.314
    temp_kelvin = temp_celsius + 273.15
    
    # Моделирование диффузии состава в трещине
    healing_rate = np.exp(-activation_energy / (gas_constant * temp_kelvin))
    
    # Эффективность после цикла самовосстановления
    final_integrity = initial_efficiency * (1 - (crack_depth_mm * 0.05)) * (1 + healing_rate)
    
    # Физический лимит (энергия сохраняется, эффективность < 95%)
    return min(final_integrity, 0.949)

crack = 1.2
temp = 25.0
efficiency = simulate_healing_efficiency(crack, temp)

print(f"Crack Depth: {crack} mm")
print(f"Ambient Temp: {temp} C")
print(f"Post-Healing Structural Efficiency: {efficiency:.4f}")