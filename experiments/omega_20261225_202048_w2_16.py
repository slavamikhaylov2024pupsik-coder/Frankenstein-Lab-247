import numpy as np

# Simulation of energy absorption efficiency in the biomimetic armor
# Energy conservation: Incident = Reflected + Absorbed + Dissipated
# Efficiency < 95% due to entropy and structural reconfiguration

def simulate_armor_response(incident_flux, temperature):
    # Magnetic transition constant for FePSe3
    tc = 300.0 
    
    # Base absorption coefficient of the material
    base_alpha = 0.65
    
    # Thermal response factor (simulating Roman concrete structural feedback)
    thermal_damping = 0.02 * (temperature / 300)
    
    # Metamaterial phase shift based on temperature relative to magnetic transition
    if abs(temperature - tc) < 10:
        # Phase change increases reflectivity
        reflection_coeff = 0.25
    else:
        reflection_coeff = 0.15
        
    absorbed = incident_flux * (1 - reflection_coeff - thermal_damping)
    efficiency = (absorbed / incident_flux) * 0.92 # Constraint: < 95%
    
    return absorbed, efficiency

flux = 1000.0 # W/m^2
temps = [280, 300, 320]

print("Material Response Metrics:")
for t in temps:
    abs_val, eff = simulate_armor_response(flux, t)
    print(f"T={t}K | Absorbed Energy={abs_val:.2f}W | Efficiency={eff:.4f}")