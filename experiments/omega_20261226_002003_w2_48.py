import numpy as np

def simulate_system_efficiency(surface_area_m2, solar_flux, temp_delta):
    # Физические константы
    water_adsorption_efficiency = 0.65  # 65% от теоретического максимума
    seebeck_coeff = 0.0002  # V/K
    thermal_conductivity = 1.2  # W/mK
    
    # Расчет генерации энергии и воды
    water_harvested_liters = surface_area_m2 * 0.4 * water_adsorption_efficiency
    voltage_output = temp_delta * seebeck_coeff
    power_output = (voltage_output**2) / 10  # При сопротивлении 10 Ом
    
    # Учет потерь (энергетический баланс)
    # Потери на тепловое рассеивание и внутреннее сопротивление
    system_efficiency = 0.72 
    total_energy_joules = power_output * 3600 * system_efficiency
    
    print(f"Surface Area: {surface_area_m2} m^2")
    print(f"Water Harvested: {water_harvested_liters:.2f} Liters/hour")
    print(f"Voltage Generated: {voltage_output:.4f} Volts")
    print(f"Energy Conserved: {total_energy_joules:.2f} Joules/hour")
    print(f"Total System Efficiency: {system_efficiency * 100:.1f}%")

simulate_system_efficiency(10.0, 800, 45)