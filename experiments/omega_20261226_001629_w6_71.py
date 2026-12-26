import numpy as np

def simulate_bmr_efficiency(surface_area_cm2, humidity_percent):
    # Physics constants
    thermal_gradient_k = 15.0
    mof_adsorption_coeff = 0.42 # Theoretical max 0.85
    archaea_metabolic_rate = 0.88
    
    # Efficiency calculation (Conserved energy constraint)
    # Energy conversion limited by Carnot-like efficiency of the bio-thermal interface
    carnot_limit = 1 - (273 / 288) 
    efficiency = mof_adsorption_coeff * archaea_metabolic_rate * carnot_limit
    
    # Output calculation
    water_flux_ml_h = (surface_area_cm2 * (humidity_percent / 100.0) * efficiency) * 5.0
    
    return round(efficiency * 100, 2), round(water_flux_ml_h, 3)

area = 100.0
humidity = 30.0
eff, output = simulate_bmr_efficiency(area, humidity)

print("BMAR Simulation Results:")
print("Theoretical System Efficiency: " + str(eff) + "%")
print("Water Production Rate: " + str(output) + " ml/hour")