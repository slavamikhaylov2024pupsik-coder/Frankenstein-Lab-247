import numpy as np

def simulate_water_energy_harvesting(relative_humidity, ambient_temp_k):
    # Constants
    surface_area_m2 = 1.0
    efficiency_metamaterial = 0.65  # 65% efficiency for radiative cooling
    adsorption_capacity_g_m2 = 150.0 # g of water per m2 of MOF
    
    # Radiative cooling delta T simulation
    # Based on Stefan-Boltzmann law approximation
    stefan_boltzmann = 5.67e-8
    emissivity = 0.92
    radiative_loss = emissivity * stefan_boltzmann * (ambient_temp_k**4)
    delta_t = (radiative_loss / 100) * 0.8 # Empirical cooling drop
    
    # Water generation logic
    water_yield = (relative_humidity / 100) * adsorption_capacity_g_m2 * efficiency_metamaterial
    
    # Energy generation logic (Seebeck effect conversion from delta T)
    seebeck_coeff = 0.0002 # V/K
    voltage = delta_t * seebeck_coeff
    power_output = (voltage**2) / 10 # 10 Ohm internal resistance
    
    return {
        "water_yield_g_per_hour": water_yield,
        "cooling_drop_k": delta_t,
        "electrical_power_mw": power_output * 1000
    }

results = simulate_water_energy_harvesting(45.0, 300.0)
print("Simulation Metrics:")
print(f"Water Yield: {results['water_yield_g_per_hour']:.2f} g/h")
print(f"Temperature Drop: {results['cooling_drop_k']:.2f} K")
print(f"Power Output: {results['electrical_power_mw']:.4f} mW")