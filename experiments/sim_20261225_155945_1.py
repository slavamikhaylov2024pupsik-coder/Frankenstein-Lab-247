import numpy as np

def simulate_photosynthetic_efficiency(light_intensity, shade_factor):
    # Параметры фотосинтеза Bergenia purpurascens
    # light_intensity: мкмоль фотонов / м^2 / с
    # shade_factor: коэффициент затенения (0-1)
    
    max_efficiency = 0.082  # Максимальная квантовая эффективность (физический предел < 95%)
    base_rate = 0.45
    
    # Моделирование адаптации к тени: при низком свете эффективность растет
    adaptation = 1.0 + (1.0 - shade_factor) * 0.5
    
    # Расчет выхода кислорода (мг/час)
    oxygen_output = (light_intensity * max_efficiency * base_rate * adaptation)
    
    # Учет деградации матрицы (КПД < 95%)
    system_efficiency = 0.92
    return oxygen_output * system_efficiency

light_levels = [50, 150, 300]
shade = 0.7

for intensity in light_levels:
    output = simulate_photosynthetic_efficiency(intensity, shade)
    print(f"Intensity: {intensity} umol, O2 Output: {output:.2f} mg/h")