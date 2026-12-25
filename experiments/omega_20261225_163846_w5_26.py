import numpy as np

def simulate_energy_harvesting(area_m2, light_intensity_w_m2):
    # Efficiency is capped at 12% for organic/botanical hybrid cells
    base_efficiency = 0.12
    # Atmospheric and physiological degradation factor
    degradation_factor = 0.92 
    
    # Physics: Power = Area * Intensity * Efficiency * Degradation
    power_output = area_m2 * light_intensity_w_m2 * base_efficiency * degradation_factor
    
    # Calculate electrical parameters
    voltage = 0.6  # Standard Voc for organic cell interface
    current = power_output / voltage
    
    return power_output, current

area = 2.5
intensity = 800
power, amps = simulate_energy_harvesting(area, intensity)

print(f"Device Surface Area: {area} m2")
print(f"Simulated Power Output: {power:.2f} W")
print(f"Simulated Current: {amps:.2f} A")
print(f"System Efficiency: {(power / (area * intensity)) * 100:.2f} %")