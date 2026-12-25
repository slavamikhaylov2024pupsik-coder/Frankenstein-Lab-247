import numpy as np

def simulate_shield_efficiency(radiation_flux, biomass_density):
    # Physics constraint: Efficiency must be < 95% due to entropy
    # Energy_out = Energy_in * (1 - decay_rate)
    decay_rate = 0.08 
    metabolic_conversion = 0.85
    
    # Conservation of Energy: E_total_in = E_absorbed + E_reflected + E_wasted
    absorption_factor = 0.92
    
    efficiency = absorption_factor * (1 - decay_rate)
    
    # Calculate energy harvested by extremophiles
    energy_harvested = radiation_flux * biomass_density * metabolic_conversion
    
    return efficiency, energy_harvested

flux = 500.0 # W/m^2
biomass = 0.12 # kg/m^2

eff, harvested = simulate_shield_efficiency(flux, biomass)

print("System Efficiency: ", round(eff * 100, 2), "%")
print("Energy Harvested (Watts/sqm): ", round(harvested, 4))
print("Thermal Loss (Watts/sqm): ", round(flux * (1 - eff), 4))