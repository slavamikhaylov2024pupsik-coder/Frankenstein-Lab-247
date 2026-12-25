import numpy as np

def simulate_bio_photovoltaic_efficiency(lux_intensity):
    # Параметры: эффективность преобразования био-пленки < 95%
    # Учитываем порог насыщения фотосинтеза
    max_efficiency = 0.12  # Реалистичный КПД для био-фотоэлектрики
    saturation_point = 600
    
    if lux_intensity < saturation_point:
        efficiency = max_efficiency * (lux_intensity / saturation_point)
    else:
        efficiency = max_efficiency * (1 - (lux_intensity - saturation_point) / 2000)
    
    # Расчет выходной мощности (Вт/м2)
    power_output = lux_intensity * efficiency
    return round(power_output, 4)

def run_simulation():
    light_levels = [100, 300, 600, 900, 1200]
    print("Simulation of Bio-Photovoltaic Output:")
    for lux in light_levels:
        output = simulate_bio_photovoltaic_efficiency(lux)
        print(f"Input: {lux} lux | Output Power: {output} W/m2")

if __name__ == "__main__":
    run_simulation()