import numpy as np

def simulate_hpa_d_efficiency(relative_humidity, irradiance):
    # Physics parameters
    ambient_temp = 298.0
    mof_capacity = 0.45  # g water per g material
    magnetic_phase_shift = 0.12 # Effective efficiency factor
    
    # Conservation of energy: delta_H = Q_absorbed * efficiency
    # Assuming water release requires breaking coordinate bonds in MOF
    heat_of_adsorption = 2260.0 # J/g
    
    water_adsorbed = mof_capacity * (relative_humidity / 100.0)
    energy_input = irradiance * magnetic_phase_shift
    
    # Efficiency calculation (limited to < 95%)
    # Water yield (g) vs Energy cost (J)
    thermal_loss = 0.15 
    efficiency = (1.0 - thermal_loss) * (energy_input / (water_adsorbed * heat_of_adsorption + 1e-6))
    
    # Clamp efficiency to physical reality
    final_efficiency = min(0.94, max(0.01, efficiency))
    water_yield = water_adsorbed * final_efficiency
    
    return water_yield, final_efficiency

rh = 35.0
sun = 800.0
yield_g, eff = simulate_hpa_d_efficiency(rh, sun)

print("HPA-D Simulation Results:")
print("Input Humidity: " + str(rh) + " %")
print("Solar Irradiance: " + str(sun) + " W/m2")
print("Yield per gram of material: " + str(round(yield_g, 4)) + " g")
print("System Efficiency: " + str(round(eff * 100, 2)) + " %")