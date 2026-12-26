import numpy as np

def simulate_morphing_actuator(pressure_mpa, conductivity):
    # Коэффициент полезного действия системы (Efficiency < 95%)
    # Эффективность зависит от вязкости геля и теплопотерь
    efficiency = 0.92
    
    # Расчет расширения ткани (аналог клеточного давления суккулентов)
    # V_expansion = (k * pressure) * adaptation_factor
    adaptation_factor = 1.0 - (0.1 * np.exp(-conductivity))
    expansion_volume = (0.45 * pressure_mpa) * adaptation_factor
    
    # Выходная энергия (энергия движения ткани)
    energy_output = expansion_volume * pressure_mpa * efficiency
    
    return energy_output, expansion_volume

pressure = 5.0 # Mpa
neural_signal_quality = 0.8 # Низкий уровень шума

output, volume = simulate_morphing_actuator(pressure, neural_signal_quality)

print("Simulated Morphing Actuator Metrics:")
print(f"Applied Pressure: {pressure} MPa")
print(f"Volume Expansion (arbitrary units): {volume:.4f}")
print(f"Energy Output (Joules): {output:.4f}")
print(f"System Efficiency: 92.0%")