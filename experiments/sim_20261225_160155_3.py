import numpy as np

def simulate_sensing_efficiency(concentration_pfoa, surface_area_factor):
    # Моделирование эффективности захвата PFAS на UV-aged polystyrene (APS)
    # Использование параметров из Source B
    base_efficiency = 0.88
    degradation_factor = 0.05
    
    # Расчет адсорбционной емкости (mg/g)
    adsorption_capacity = concentration_pfoa * surface_area_factor * base_efficiency
    
    # Учет потери эффективности из-за старения материала (UV-aging)
    final_efficiency = base_efficiency - (degradation_factor * (1 - surface_area_factor))
    
    return round(adsorption_capacity, 3), round(final_efficiency * 100, 2)

pfoa_level = 5.5 # mg/L
surface_quality = 0.92 # коэффициент чистоты поверхности APS

capacity, efficiency = simulate_sensing_efficiency(pfoa_level, surface_quality)

print(f"Calculated Adsorption Capacity: {capacity} mg/g")
print(f"Device Detection Efficiency: {efficiency} %")