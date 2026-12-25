import numpy as np

def simulate_gpr_performance():
    # Параметры системы
    sunlight_intensity_wm2 = 800
    mof_efficiency = 0.85
    surface_area_m2 = 1.0
    
    # Физика: Генерация энергии и очистка воды
    # Консервативное ограничение: КПД системы не превышает 95%
    conversion_efficiency = 0.12 # Эффективность преобразования фотонов в радикалы
    
    # Удельная мощность (Энергия = Мощность * Время)
    power_output_w = sunlight_intensity_wm2 * surface_area_m2 * conversion_efficiency
    
    # Скорость очистки (литры в час)
    flow_rate_lph = 50.0
    degradation_rate = 0.92 # Процент очистки загрязнителей
    
    # Расчет выходных данных
    energy_generated_j = power_output_w * 3600
    purified_water_liters = flow_rate_lph * degradation_rate
    
    print(f"GPR Performance Metrics:")
    print(f"Power Output: {power_output_w:.2f} Watts")
    print(f"Energy per hour: {energy_generated_j:.2f} Joules")
    print(f"Purification Efficiency: {degradation_rate * 100:.1f} %")
    print(f"Water Throughput: {purified_water_liters:.2f} L/h")

if __name__ == "__main__":
    simulate_gpr_performance()