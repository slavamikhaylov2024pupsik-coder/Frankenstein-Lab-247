import numpy as np

def simulate_qrcs_performance(mof_mass_kg, solar_irradiance_wm2):
    # Constants
    thermal_efficiency = 0.88
    conversion_rate = 0.042 # Liters per cycle per kg of MOF
    phase_transition_energy_density = 120.0 # J/g
    
    # Physics Simulation
    absorbed_energy = solar_irradiance_wm2 * 0.95 * 0.15 # 15 percent surface absorption
    water_yield = (mof_mass_kg * conversion_rate) * (absorbed_energy / (phase_transition_energy_density * 1000))
    
    # Conservation of Energy Constraint
    max_theoretical_yield = mof_mass_kg * 0.05
    actual_yield = min(water_yield, max_theoretical_yield) * thermal_efficiency
    
    print(f"Simulation Results for QRCS Module:")
    print(f"Input Solar Flux: {solar_irradiance_wm2} W/m2")
    print(f"MOF Mass: {mof_mass_kg} kg")
    print(f"Water Production Rate: {actual_yield:.4f} Liters/hour")
    print(f"Energy Conversion Efficiency: {thermal_efficiency * 100:.1f}%")

if __name__ == "__main__":
    simulate_qrcs_performance(mof_mass_kg=2.5, solar_irradiance_wm2=650)