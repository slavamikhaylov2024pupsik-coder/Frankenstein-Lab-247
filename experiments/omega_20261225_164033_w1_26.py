import numpy as np

def simulate_pfas_degradation(initial_pfas_mg, bacteria_density, pressure_pa):
    # Efficiency is limited by biological metabolic rates and vacuum kinetics
    # Max efficiency < 95%
    base_rate = 0.85
    pressure_factor = 1.0 - (pressure_pa / 101325.0) * 0.1
    bio_factor = np.clip(bacteria_density * 0.05, 0, 1)
    
    efficiency = base_rate * pressure_factor * bio_factor
    
    degraded_pfas = initial_pfas_mg * efficiency
    fluorine_recovered = degraded_pfas * 0.72 # Stoichiometric approximation
    
    return degraded_pfas, fluorine_recovered, efficiency

# Simulation parameters
pfas_load = 500.0 # mg
microbes = 18.5 # density units
vac_pressure = 500.0 # Pa

degraded, recovered, eff = simulate_pfas_degradation(pfas_load, microbes, vac_pressure)

print(f"PFAS Input (mg): {pfas_load}")
print(f"System Efficiency: {eff:.4f}")
print(f"Degraded PFAS (mg): {degraded:.2f}")
print(f"Recovered Fluorine (mg): {recovered:.2f}")