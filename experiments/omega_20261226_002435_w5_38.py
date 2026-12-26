import numpy as np

def simulate_harvesting_cycle(surface_area_m2, humidity_percent):
    # constants
    solar_irradiance_w_m2 = 800
    mof_efficiency = 0.22 
    thermal_gradient_conversion = 0.08
    water_condensation_rate_g_m2 = 0.5 * humidity_percent
    
    # physics simulation
    energy_solar = surface_area_m2 * solar_irradiance_w_m2 * mof_efficiency
    energy_thermal = water_condensation_rate_g_m2 * 2260 * thermal_gradient_conversion
    
    total_output = energy_solar + energy_thermal
    
    # system loss (not exceeding 95% efficiency constraint)
    final_output = total_output * 0.92
    
    return final_output, water_condensation_rate_g_m2

area = 1.5
humidity = 45.0
power, water = simulate_harvesting_cycle(area, humidity)

print(f"Surface Area: {area} m^2")
print(f"Calculated Electrical Output: {power:.2f} W")
print(f"Water Yield: {water:.2f} L/m^2/cycle")