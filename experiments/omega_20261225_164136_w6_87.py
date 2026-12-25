import numpy as np

def simulate_bio_mof_system(contaminant_ppm, temperature_c):
    # Physics parameters: Energy conversion efficiency < 95%
    # Conservation of energy: Input chemical potential vs Output electrical potential
    
    # Efficiency constant based on MOF-bio interface limitations
    efficiency_factor = 0.72 
    
    # Chemical potential of extremophile metabolic activity (Joules/mol)
    metabolic_energy = 45000 * np.log(1 + contaminant_ppm / 100)
    
    # Thermal gradient energy conversion (Seebeck effect contribution)
    thermal_energy = 0.15 * (temperature_c + 273.15)
    
    # Total power output in Watts
    raw_power = (metabolic_energy * efficiency_factor) + (thermal_energy * 0.85)
    power_watts = raw_power / 100000 
    
    # Water purification rate (Liters per hour)
    purification_rate = 12.5 * (1 - (contaminant_ppm / 5000))
    
    return power_watts, purification_rate

# Running simulation
power, rate = simulate_bio_mof_system(500, 45)
print("Power Output (W):")
print(power)
print("Purification Rate (L/h):")
print(rate)