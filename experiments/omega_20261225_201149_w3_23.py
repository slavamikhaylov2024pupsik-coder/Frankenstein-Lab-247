import numpy as np

def simulate_atc_performance(temperature_c, humidity_percent):
    """
    Simulation of the Aciduliprofundum-MOF hybrid energy-water system.
    Efficiency limited by thermodynamic entropy and metabolic rate of extremophiles.
    """
    # Physical constants
    surface_area_m2 = 1.0
    max_theoretical_efficiency = 0.95
    
    # Metabolic energy conversion factor (Joules per gram of biomass)
    biomass_density_g_m2 = 15.0
    metabolic_rate_constant = 0.082 
    
    # Water extraction (condensation physics)
    # Efficiency drops as temperature increases
    water_flux_kg_h = (humidity_percent / 100) * 0.45 * (1 - (temperature_c / 200))
    
    # Energy output (Metabolic + MOF supercapacitor discharge)
    energy_output_j = (biomass_density_g_m2 * metabolic_rate_constant * temperature_c) * 0.65
    
    # Efficiency calculation
    actual_efficiency = (energy_output_j / 1000) * max_theoretical_efficiency
    
    return {
        "energy_joules": round(energy_output_j, 2),
        "water_liters_h": round(max(0, water_flux_kg_h), 3),
        "system_efficiency": round(min(actual_efficiency, max_theoretical_efficiency), 4)
    }

# Execution
results = simulate_atc_performance(temperature_c=25, humidity_percent=40)
print("--- ATC Performance Report ---")
print(f"Energy Generated: {results['energy_joules']} J")
print(f"Water Production: {results['water_liters_h']} L/h")
print(f"System Efficiency: {results['system_efficiency'] * 100}%")